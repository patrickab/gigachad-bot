# `pi-host/src/tools/browserStream.ts`

Browser stream route `WS /browser/stream?session=<SessionId>` (contract session-browser, "pi-host stream route").

## Directory

- [`pi-host/src/tools/`](../tools.md)

## Imports

- [`pi-host/src/json.ts`](../json.ts.md)

## Imported by

- [`pi-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BROWSER_STREAM_PATH`](#interface-BROWSER_STREAM_PATH) | constant | ×1 | ×1 |  | `pi-host/src/tools/browserStream.ts:18` |
| [`BrowserStreamSessions`](#interface-BrowserStreamSessions) | type | ×1 | ×1 | The part of contract session-browser's `BrowserSessions` the stream route uses. | `pi-host/src/tools/browserStream.ts:24-31` |
| [`BrowserStreamSocketData`](#interface-BrowserStreamSocketData) | type | ×1 | ×2 | The data of one browser stream socket; its id is the control holder id it takes control with. | `pi-host/src/tools/browserStream.ts:34-44` |
| [`createBrowserStream`](#interface-createBrowserStream) | function | ×1 | ×1 |  | `pi-host/src/tools/browserStream.ts:73-169` |
| [`BrowserControl`](#interface-BrowserControl) | type | ×0 | ×0 | Contract session-browser's `BrowserControl`. | `pi-host/src/tools/browserStream.ts:21` |
| [`BrowserStream`](#interface-BrowserStream) | type | ×0 | ×0 |  | `pi-host/src/tools/browserStream.ts:49-57` |

<a id="interface-BROWSER_STREAM_PATH"></a>

**`BROWSER_STREAM_PATH`** · `pi-host/src/tools/browserStream.ts:18` · constant · ×1 files · ×1 uses

```ts
export const BROWSER_STREAM_PATH
```

<a id="interface-BrowserStreamSessions"></a>

**`BrowserStreamSessions`** · `pi-host/src/tools/browserStream.ts:24-31` · type · ×1 files · ×1 uses

```ts
export type BrowserStreamSessions
```

The part of contract session-browser's `BrowserSessions` the stream route uses.

<a id="interface-BrowserStreamSocketData"></a>

**`BrowserStreamSocketData`** · `pi-host/src/tools/browserStream.ts:34-44` · type · ×1 files · ×2 uses

```ts
export type BrowserStreamSocketData
```

The data of one browser stream socket; its id is the control holder id it takes control with.

<a id="interface-createBrowserStream"></a>

**`createBrowserStream`** · `pi-host/src/tools/browserStream.ts:73-169` · function · ×1 files · ×1 uses

```ts
export function createBrowserStream(sessions: BrowserStreamSessions): BrowserStream
```

<a id="interface-BrowserControl"></a>

**`BrowserControl`** · `pi-host/src/tools/browserStream.ts:21` · type · ×0 files · ×0 uses

```ts
export type BrowserControl
```

Contract session-browser's `BrowserControl`.

<a id="interface-BrowserStream"></a>

**`BrowserStream`** · `pi-host/src/tools/browserStream.ts:49-57` · type · ×0 files · ×0 uses

```ts
export type BrowserStream
```
