# `src/frontend/lib/client/streams/threadBrowser.ts`

Streams the web browser an agent uses as live images and sends the user's mouse and keyboard input to it.

The user can watch the agent's Chrome and take over control. The backend relays the socket to genai-host, which relays the screencast of the agent-browser tool.

Consumes:
- The thread's browser socket, with agent-browser's frame and input messages and genai-host's `gigachad.*` messages

Provides:
- Frames, open pages, who holds control, whether a browser runs, and the connection state
- Input, control, viewport and start requests

Invariants:
- Each frame is acknowledged once the listener has drawn it: the sender paces its frames on the acknowledgements
- Input is sent only while the last status says this socket holds control

Facts:
- It does not use the shared reconnect core, so that a browser that fails to start does not mark the whole app as offline
- Close codes 1008 and 4404 are final; every other close is retried with backoff up to 30 s
- A frame is acknowledged even when drawing it failed
- The viewport size is remembered and sent again on every reconnect, control is not
- It sends no `config` message, so it sets no frame-rate cap: the rate is bounded by the acknowledgements alone
- Watching starts no browser; `start()` asks for one

## Directory

- [`src/frontend/lib/client/streams/`](../streams.md)

## Imports

- [`src/frontend/lib/client/urls.ts`](../urls.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BrowserPage`](#interface-BrowserPage) | interface | ×2 | ×3 | A page the agent has open in its browser; the stream shows the active one. | `src/frontend/lib/client/streams/threadBrowser.ts:37-42` |
| [`BrowserStatus`](#interface-BrowserStatus) | interface | ×2 | ×4 | Who controls the browser, as genai-host reports it on open and on every change. | `src/frontend/lib/client/streams/threadBrowser.ts:16-26` |
| [`BrowserConnection`](#interface-BrowserConnection) | interface | ×1 | ×3 |  | `src/frontend/lib/client/streams/threadBrowser.ts:57-61` |
| [`BrowserFrame`](#interface-BrowserFrame) | interface | ×1 | ×1 | One screencast frame: a base64 JPEG of the page at its device size in CSS pixels. | `src/frontend/lib/client/streams/threadBrowser.ts:29-34` |
| [`BrowserInput`](#interface-BrowserInput) | type | ×1 | ×2 | Owner input in page coordinates, the shapes agent-browser's stream takes. | `src/frontend/lib/client/streams/threadBrowser.ts:47-52` |
| [`MouseButton`](#interface-MouseButton) | type | ×1 | ×1 |  | `src/frontend/lib/client/streams/threadBrowser.ts:44` |
| [`ThreadBrowserSession`](#interface-ThreadBrowserSession) | interface | ×1 | ×1 |  | `src/frontend/lib/client/streams/threadBrowser.ts:73-84` |
| [`openThreadBrowser`](#interface-openThreadBrowser) | function | ×1 | ×1 | Open `threadId`'s browser stream and keep it open, reconnecting, until `close()`. | `src/frontend/lib/client/streams/threadBrowser.ts:131-243` |
| [`BrowserConnectionState`](#interface-BrowserConnectionState) | type | ×0 | ×0 | `refused`: the backend will not serve this thread's browser to this login; no retry. | `src/frontend/lib/client/streams/threadBrowser.ts:55` |
| [`BrowserHolder`](#interface-BrowserHolder) | type | ×0 | ×0 |  | `src/frontend/lib/client/streams/threadBrowser.ts:13` |
| [`ThreadBrowserListener`](#interface-ThreadBrowserListener) | interface | ×0 | ×0 |  | `src/frontend/lib/client/streams/threadBrowser.ts:63-71` |

<a id="interface-BrowserPage"></a>

**`BrowserPage`** · `src/frontend/lib/client/streams/threadBrowser.ts:37-42` · interface · ×2 files · ×3 uses

```ts
export interface BrowserPage
```

A page the agent has open in its browser; the stream shows the active one.

<a id="interface-BrowserStatus"></a>

**`BrowserStatus`** · `src/frontend/lib/client/streams/threadBrowser.ts:16-26` · interface · ×2 files · ×4 uses

```ts
export interface BrowserStatus
```

Who controls the browser, as genai-host reports it on open and on every change.

<a id="interface-BrowserConnection"></a>

**`BrowserConnection`** · `src/frontend/lib/client/streams/threadBrowser.ts:57-61` · interface · ×1 files · ×3 uses

```ts
export interface BrowserConnection
```

<a id="interface-BrowserFrame"></a>

**`BrowserFrame`** · `src/frontend/lib/client/streams/threadBrowser.ts:29-34` · interface · ×1 files · ×1 uses

```ts
export interface BrowserFrame
```

One screencast frame: a base64 JPEG of the page at its device size in CSS pixels.

<a id="interface-BrowserInput"></a>

**`BrowserInput`** · `src/frontend/lib/client/streams/threadBrowser.ts:47-52` · type · ×1 files · ×2 uses

```ts
export type BrowserInput
```

Owner input in page coordinates, the shapes agent-browser's stream takes.

<a id="interface-MouseButton"></a>

**`MouseButton`** · `src/frontend/lib/client/streams/threadBrowser.ts:44` · type · ×1 files · ×1 uses

```ts
export type MouseButton
```

<a id="interface-ThreadBrowserSession"></a>

**`ThreadBrowserSession`** · `src/frontend/lib/client/streams/threadBrowser.ts:73-84` · interface · ×1 files · ×1 uses

```ts
export interface ThreadBrowserSession
```

<a id="interface-openThreadBrowser"></a>

**`openThreadBrowser`** · `src/frontend/lib/client/streams/threadBrowser.ts:131-243` · function · ×1 files · ×1 uses

```ts
export function openThreadBrowser(threadId: string, listener: ThreadBrowserListener): ThreadBrowserSession
```

Open `threadId`'s browser stream and keep it open, reconnecting, until `close()`.

<a id="interface-BrowserConnectionState"></a>

**`BrowserConnectionState`** · `src/frontend/lib/client/streams/threadBrowser.ts:55` · type · ×0 files · ×0 uses

```ts
export type BrowserConnectionState
```

`refused`: the backend will not serve this thread's browser to this login; no retry.

<a id="interface-BrowserHolder"></a>

**`BrowserHolder`** · `src/frontend/lib/client/streams/threadBrowser.ts:13` · type · ×0 files · ×0 uses

```ts
export type BrowserHolder
```

<a id="interface-ThreadBrowserListener"></a>

**`ThreadBrowserListener`** · `src/frontend/lib/client/streams/threadBrowser.ts:63-71` · interface · ×0 files · ×0 uses

```ts
export interface ThreadBrowserListener
```
