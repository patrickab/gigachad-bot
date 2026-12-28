# `genai-host/src/tools/browserStream.ts`

WebSocket route that streams a thread's browser live to the user's Browser panel and passes the user's input back.

It sits between the panel and agent-browser's own stream server. The user's mouse and keyboard input passes only after this panel took control from the agent, and the stream pauses when nothing happens.

Consumes:
- The browser sessions adapter for stream port, control, viewport and viewer counting
- agent-browser's local stream server with `pacing=ack`

Provides:
- WS /browser/stream?session=<id>, served by server.ts behind the full token
- Status messages to the panel: who holds control, whether the agent acts, whether a browser runs

Invariants:
- agent-browser paces frames on acks, so the quiet pause works by holding back the client's `ack`; `gigachad.resume` lets it go on
- Input waiting for the upstream is checked against control again when it is sent
- The client is closed with 1011 when the browser fails to start and 1012 when the upstream closes later
- Closing the socket releases the control it held and ends its count as a viewer
- Watching alone starts no browser

State:
- Per socket: queued messages until the upstream opens, the held acknowledgement, the time of last activity, whether a browser runs

Facts:
- The agent counts as quiet after 10 s; an agent action, control change, resize or `gigachad.resume` sends the held ack on
- A client's `config` messages are passed to agent-browser unchanged
- Viewport sizes outside the limits and client messages of unknown type are dropped

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/json.ts`](../json.ts.md)

## Imported by

- [`genai-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BROWSER_STREAM_PATH`](#interface-BROWSER_STREAM_PATH) | constant | ×1 | ×1 |  | `genai-host/src/tools/browserStream.ts:28` |
| [`BrowserStreamSessions`](#interface-BrowserStreamSessions) | type | ×1 | ×1 | The part of contract session-browser's `BrowserSessions` the stream route uses. | `genai-host/src/tools/browserStream.ts:34-48` |
| [`BrowserStreamSocketData`](#interface-BrowserStreamSocketData) | type | ×1 | ×2 | The data of one browser stream socket; its id is the control holder id it takes control with. | `genai-host/src/tools/browserStream.ts:51-70` |
| [`createBrowserStream`](#interface-createBrowserStream) | function | ×1 | ×1 |  | `genai-host/src/tools/browserStream.ts:106-275` |
| [`BrowserControl`](#interface-BrowserControl) | type | ×0 | ×0 | Contract session-browser's `BrowserControl`. | `genai-host/src/tools/browserStream.ts:31` |
| [`BrowserStream`](#interface-BrowserStream) | type | ×0 | ×0 |  | `genai-host/src/tools/browserStream.ts:75-83` |

<a id="interface-BROWSER_STREAM_PATH"></a>

**`BROWSER_STREAM_PATH`** · `genai-host/src/tools/browserStream.ts:28` · constant · ×1 files · ×1 uses

```ts
export const BROWSER_STREAM_PATH
```

<a id="interface-BrowserStreamSessions"></a>

**`BrowserStreamSessions`** · `genai-host/src/tools/browserStream.ts:34-48` · type · ×1 files · ×1 uses

```ts
export type BrowserStreamSessions
```

The part of contract session-browser's `BrowserSessions` the stream route uses.

<a id="interface-BrowserStreamSocketData"></a>

**`BrowserStreamSocketData`** · `genai-host/src/tools/browserStream.ts:51-70` · type · ×1 files · ×2 uses

```ts
export type BrowserStreamSocketData
```

The data of one browser stream socket; its id is the control holder id it takes control with.

<a id="interface-createBrowserStream"></a>

**`createBrowserStream`** · `genai-host/src/tools/browserStream.ts:106-275` · function · ×1 files · ×1 uses

```ts
export function createBrowserStream(sessions: BrowserStreamSessions, { quietMs = DEFAULT_QUIET_MS } = {}): BrowserStream
```

<a id="interface-BrowserControl"></a>

**`BrowserControl`** · `genai-host/src/tools/browserStream.ts:31` · type · ×0 files · ×0 uses

```ts
export type BrowserControl
```

Contract session-browser's `BrowserControl`.

<a id="interface-BrowserStream"></a>

**`BrowserStream`** · `genai-host/src/tools/browserStream.ts:75-83` · type · ×0 files · ×0 uses

```ts
export type BrowserStream
```
