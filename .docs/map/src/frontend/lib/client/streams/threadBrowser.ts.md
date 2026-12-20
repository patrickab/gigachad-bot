# `src/frontend/lib/client/streams/threadBrowser.ts`

A thread's browser stream (`WS /api/threads/{thread_id}/browser`, contract session-browser): the agent's Chrome as JPEG…

## Directory

- [`src/frontend/lib/client/streams/`](../streams.md)

## Imports

- [`src/frontend/lib/client/urls.ts`](../urls.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BrowserStatus`](#interface-BrowserStatus) | interface | ×2 | ×4 | Who controls the browser, as pi-host reports it on open and on every change. | `src/frontend/lib/client/streams/threadBrowser.ts:14-22` |
| [`BrowserConnection`](#interface-BrowserConnection) | interface | ×1 | ×3 |  | `src/frontend/lib/client/streams/threadBrowser.ts:45-49` |
| [`BrowserFrame`](#interface-BrowserFrame) | interface | ×1 | ×1 | One screencast frame: a base64 JPEG of the page at its device size in CSS pixels. | `src/frontend/lib/client/streams/threadBrowser.ts:25-30` |
| [`BrowserInput`](#interface-BrowserInput) | type | ×1 | ×2 | Owner input in page coordinates, the shapes agent-browser's stream takes. | `src/frontend/lib/client/streams/threadBrowser.ts:35-40` |
| [`MouseButton`](#interface-MouseButton) | type | ×1 | ×1 |  | `src/frontend/lib/client/streams/threadBrowser.ts:32` |
| [`ThreadBrowserSession`](#interface-ThreadBrowserSession) | interface | ×1 | ×1 |  | `src/frontend/lib/client/streams/threadBrowser.ts:59-66` |
| [`openThreadBrowser`](#interface-openThreadBrowser) | function | ×1 | ×1 | Open `threadId`'s browser stream and keep it open, reconnecting, until `close()`. | `src/frontend/lib/client/streams/threadBrowser.ts:105-193` |
| [`BrowserConnectionState`](#interface-BrowserConnectionState) | type | ×0 | ×0 | `refused`: the backend will not serve this thread's browser to this login; no retry. | `src/frontend/lib/client/streams/threadBrowser.ts:43` |
| [`BrowserHolder`](#interface-BrowserHolder) | type | ×0 | ×0 |  | `src/frontend/lib/client/streams/threadBrowser.ts:11` |
| [`ThreadBrowserListener`](#interface-ThreadBrowserListener) | interface | ×0 | ×0 |  | `src/frontend/lib/client/streams/threadBrowser.ts:51-57` |

<a id="interface-BrowserStatus"></a>

**`BrowserStatus`** · `src/frontend/lib/client/streams/threadBrowser.ts:14-22` · interface · ×2 files · ×4 uses

```ts
export interface BrowserStatus
```

Who controls the browser, as pi-host reports it on open and on every change.

<a id="interface-BrowserConnection"></a>

**`BrowserConnection`** · `src/frontend/lib/client/streams/threadBrowser.ts:45-49` · interface · ×1 files · ×3 uses

```ts
export interface BrowserConnection
```

<a id="interface-BrowserFrame"></a>

**`BrowserFrame`** · `src/frontend/lib/client/streams/threadBrowser.ts:25-30` · interface · ×1 files · ×1 uses

```ts
export interface BrowserFrame
```

One screencast frame: a base64 JPEG of the page at its device size in CSS pixels.

<a id="interface-BrowserInput"></a>

**`BrowserInput`** · `src/frontend/lib/client/streams/threadBrowser.ts:35-40` · type · ×1 files · ×2 uses

```ts
export type BrowserInput
```

Owner input in page coordinates, the shapes agent-browser's stream takes.

<a id="interface-MouseButton"></a>

**`MouseButton`** · `src/frontend/lib/client/streams/threadBrowser.ts:32` · type · ×1 files · ×1 uses

```ts
export type MouseButton
```

<a id="interface-ThreadBrowserSession"></a>

**`ThreadBrowserSession`** · `src/frontend/lib/client/streams/threadBrowser.ts:59-66` · interface · ×1 files · ×1 uses

```ts
export interface ThreadBrowserSession
```

<a id="interface-openThreadBrowser"></a>

**`openThreadBrowser`** · `src/frontend/lib/client/streams/threadBrowser.ts:105-193` · function · ×1 files · ×1 uses

```ts
export function openThreadBrowser(threadId: string, listener: ThreadBrowserListener): ThreadBrowserSession
```

Open `threadId`'s browser stream and keep it open, reconnecting, until `close()`.

<a id="interface-BrowserConnectionState"></a>

**`BrowserConnectionState`** · `src/frontend/lib/client/streams/threadBrowser.ts:43` · type · ×0 files · ×0 uses

```ts
export type BrowserConnectionState
```

`refused`: the backend will not serve this thread's browser to this login; no retry.

<a id="interface-BrowserHolder"></a>

**`BrowserHolder`** · `src/frontend/lib/client/streams/threadBrowser.ts:11` · type · ×0 files · ×0 uses

```ts
export type BrowserHolder
```

<a id="interface-ThreadBrowserListener"></a>

**`ThreadBrowserListener`** · `src/frontend/lib/client/streams/threadBrowser.ts:51-57` · interface · ×0 files · ×0 uses

```ts
export interface ThreadBrowserListener
```
