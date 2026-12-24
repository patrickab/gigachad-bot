# `genai-host/src/tools/browserStream.ts`

Browser stream route `WS /browser/stream?session=<SessionId>` (contract session-browser, "genai-host stream route").

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/json.ts`](../json.ts.md)

## Imported by

- [`genai-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BROWSER_STREAM_PATH`](#interface-BROWSER_STREAM_PATH) | constant | ×1 | ×1 |  | `genai-host/src/tools/browserStream.ts:23` |
| [`BrowserStreamSessions`](#interface-BrowserStreamSessions) | type | ×1 | ×1 | The part of contract session-browser's `BrowserSessions` the stream route uses. | `genai-host/src/tools/browserStream.ts:29-39` |
| [`BrowserStreamSocketData`](#interface-BrowserStreamSocketData) | type | ×1 | ×2 | The data of one browser stream socket; its id is the control holder id it takes control with. | `genai-host/src/tools/browserStream.ts:42-56` |
| [`createBrowserStream`](#interface-createBrowserStream) | function | ×1 | ×1 |  | `genai-host/src/tools/browserStream.ts:92-223` |
| [`BrowserControl`](#interface-BrowserControl) | type | ×0 | ×0 | Contract session-browser's `BrowserControl`. | `genai-host/src/tools/browserStream.ts:26` |
| [`BrowserStream`](#interface-BrowserStream) | type | ×0 | ×0 |  | `genai-host/src/tools/browserStream.ts:61-69` |

<a id="interface-BROWSER_STREAM_PATH"></a>

**`BROWSER_STREAM_PATH`** · `genai-host/src/tools/browserStream.ts:23` · constant · ×1 files · ×1 uses

```ts
export const BROWSER_STREAM_PATH
```

<a id="interface-BrowserStreamSessions"></a>

**`BrowserStreamSessions`** · `genai-host/src/tools/browserStream.ts:29-39` · type · ×1 files · ×1 uses

```ts
export type BrowserStreamSessions
```

The part of contract session-browser's `BrowserSessions` the stream route uses.

<a id="interface-BrowserStreamSocketData"></a>

**`BrowserStreamSocketData`** · `genai-host/src/tools/browserStream.ts:42-56` · type · ×1 files · ×2 uses

```ts
export type BrowserStreamSocketData
```

The data of one browser stream socket; its id is the control holder id it takes control with.

<a id="interface-createBrowserStream"></a>

**`createBrowserStream`** · `genai-host/src/tools/browserStream.ts:92-223` · function · ×1 files · ×1 uses

```ts
export function createBrowserStream(sessions: BrowserStreamSessions, { quietMs = DEFAULT_QUIET_MS } = {}): BrowserStream
```

<a id="interface-BrowserControl"></a>

**`BrowserControl`** · `genai-host/src/tools/browserStream.ts:26` · type · ×0 files · ×0 uses

```ts
export type BrowserControl
```

Contract session-browser's `BrowserControl`.

<a id="interface-BrowserStream"></a>

**`BrowserStream`** · `genai-host/src/tools/browserStream.ts:61-69` · type · ×0 files · ×0 uses

```ts
export type BrowserStream
```
