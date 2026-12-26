# `genai-host/src/tools/browserStream.ts`

WebSocket route that streams a thread's browser live to the user's Browser panel and passes the user's input back.

It sits between the panel and agent-browser's own stream server. Pictures pass through unchanged; the user's mouse and keyboard input passes only after this panel took control from the agent. It pauses the stream when nothing happens.

Consumes:
- The browser sessions adapter for stream port, control, viewport and viewer counting
- agent-browser's local stream server with `pacing=ack`, which sends the next frame only after an acknowledgement

Provides:
- WS /browser/stream?session=<id>; server.ts serves it behind the full token
- Status messages to the panel: who holds control, whether the agent acts, whether a browser runs
- A client's `config` messages are passed to agent-browser unchanged

Invariants:
- User input is forwarded only while this very socket holds control, checked again when queued messages are sent
- Closing the socket releases the control it held and ends its count as a viewer
- While a person holds control the stream never pauses
- Watching alone starts no browser; only `gigachad.start` or the agent does

State:
- Per socket: queued messages until the upstream opens, the held acknowledgement, the time of last activity, whether a browser runs

Facts:
- The pause works by holding back the client's acknowledgement once the agent has been idle for 10 s; an agent action, control change or resize sends it on
- Close code 1011 means the browser did not start or its stream port could not be reached, 1012 that a running stream ended (idle shutdown or crash)
- Viewport sizes outside the limits are ignored silently
- Client messages of unknown type are dropped

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/json.ts`](../json.ts.md)

## Imported by

- [`genai-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BROWSER_STREAM_PATH`](#interface-BROWSER_STREAM_PATH) | constant | ×1 | ×1 |  | `genai-host/src/tools/browserStream.ts:26` |
| [`BrowserStreamSessions`](#interface-BrowserStreamSessions) | type | ×1 | ×1 | The part of contract session-browser's `BrowserSessions` the stream route uses. | `genai-host/src/tools/browserStream.ts:32-45` |
| [`BrowserStreamSocketData`](#interface-BrowserStreamSocketData) | type | ×1 | ×2 | The data of one browser stream socket; its id is the control holder id it takes control with. | `genai-host/src/tools/browserStream.ts:48-67` |
| [`createBrowserStream`](#interface-createBrowserStream) | function | ×1 | ×1 |  | `genai-host/src/tools/browserStream.ts:103-259` |
| [`BrowserControl`](#interface-BrowserControl) | type | ×0 | ×0 | Contract session-browser's `BrowserControl`. | `genai-host/src/tools/browserStream.ts:29` |
| [`BrowserStream`](#interface-BrowserStream) | type | ×0 | ×0 |  | `genai-host/src/tools/browserStream.ts:72-80` |

<a id="interface-BROWSER_STREAM_PATH"></a>

**`BROWSER_STREAM_PATH`** · `genai-host/src/tools/browserStream.ts:26` · constant · ×1 files · ×1 uses

```ts
export const BROWSER_STREAM_PATH
```

<a id="interface-BrowserStreamSessions"></a>

**`BrowserStreamSessions`** · `genai-host/src/tools/browserStream.ts:32-45` · type · ×1 files · ×1 uses

```ts
export type BrowserStreamSessions
```

The part of contract session-browser's `BrowserSessions` the stream route uses.

<a id="interface-BrowserStreamSocketData"></a>

**`BrowserStreamSocketData`** · `genai-host/src/tools/browserStream.ts:48-67` · type · ×1 files · ×2 uses

```ts
export type BrowserStreamSocketData
```

The data of one browser stream socket; its id is the control holder id it takes control with.

<a id="interface-createBrowserStream"></a>

**`createBrowserStream`** · `genai-host/src/tools/browserStream.ts:103-259` · function · ×1 files · ×1 uses

```ts
export function createBrowserStream(sessions: BrowserStreamSessions, { quietMs = DEFAULT_QUIET_MS } = {}): BrowserStream
```

<a id="interface-BrowserControl"></a>

**`BrowserControl`** · `genai-host/src/tools/browserStream.ts:29` · type · ×0 files · ×0 uses

```ts
export type BrowserControl
```

Contract session-browser's `BrowserControl`.

<a id="interface-BrowserStream"></a>

**`BrowserStream`** · `genai-host/src/tools/browserStream.ts:72-80` · type · ×0 files · ×0 uses

```ts
export type BrowserStream
```
