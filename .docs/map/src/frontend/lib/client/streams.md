# `src/frontend/lib/client/streams`

The frontend's live connections to the backend, which report changes and agent activity as they happen.

Open views follow other devices, running agents, files and git checkouts on disk and the agent factory (which runs coding agents in the background) through these connections; a few reads are still polled, such as a running factory task's timeline and a thread's code workspace. Some carry the new data itself, such as canvas edits, thread events or browser images; others only say that something changed, and the listener reads it again.

Except for the agent browser's stream, each one supplies how to open its connection and, where it needs them, the order of its positions, its retry delays and how long it outlives its last subscriber, and `connection.ts` does the rest: it opens on the first subscriber, retries after a drop, closes after the last one leaves and combines all states into the connection state the app shows. After a drop, a stream that knows its last position resumes from there; one without a position tells its subscribers to read their state again. The thread socket keeps a position per thread, because many threads share its one connection. A signed-in user's canvases share one socket too, but there each canvas subscription is a stream of its own on the shared core. File and folder changes are not handed to the views that watch a path but announced as file events in the neighbouring `state` directory, while git checkout reports go to that checkout's listeners. The WebSockets and EventSources are opened through `transports.ts`, which reports every received message to the platform for the performance records before the stream gets it.

## Boundaries

- A stream on the shared reconnect core reports a broken connection to it and never reconnects by itself
- A stream opens its WebSocket or EventSource through `transports.ts`, else its messages are missing from the performance records
- The agent browser's stream stays off the shared core, so a browser that fails to start does not mark the whole app as offline
- Views share a thread through `src/frontend/lib/client/state/liveThread.ts`: the thread socket takes one subscriber per thread

## Where to change

- Change retry timing, resuming after a drop or when the app counts as offline: `src/frontend/lib/client/streams/connection.ts`
- Fix agent thread events lost or repeated after a reconnect: `src/frontend/lib/client/streams/threadSocket.ts`
- Fix a view that misses changes made on another device: `src/frontend/lib/client/streams/changes.ts`
- Change how often factory views re-read while a factory is busy: `src/frontend/lib/client/streams/factoryChanges.ts`, `src/frontend/lib/client/streams/pacedRuns.ts`

## Parent

- [`src/frontend/lib/client/`](../client.md)

## Contents

| Name                                                | Description |
| --------------------------------------------------- | --- |
| [`canvas.ts`](streams/canvas.ts.md)                 | Streams the accepted edits of canvases to their editors, without gaps after a reconnect. |
| [`changes.ts`](streams/changes.ts.md)               | Streams changes to the user's documents, assets and mounts, so open views follow other devices. |
| [`connection.ts`](streams/connection.ts.md)         | The shared reconnect logic of the frontend's live streams, and the app-wide connection state. |
| [`factoryChanges.ts`](streams/factoryChanges.ts.md) | Tells factory views over one WebSocket when the factory's state changed, so they re-read instead of polling. |
| [`fileWatch.ts`](streams/fileWatch.ts.md)           | Follows disk changes of the files, folders and git checkouts open views show, over one WebSocket. |
| [`pacedRuns.ts`](streams/pacedRuns.ts.md)           | Paces a repeated read that change notices trigger: never two at once, and a rest between them. |
| [`pluginLive.ts`](streams/pluginLive.ts.md)         | Tells an open plugin page when its data or its files changed, and keeps the plugin's server running. |
| [`threadBrowser.ts`](streams/threadBrowser.ts.md)   | Streams the web browser an agent uses as live images and sends the user's mouse and keyboard input to it. |
| [`threadSocket.ts`](streams/threadSocket.ts.md)     | The page's one WebSocket for agent threads, carrying live events of every open thread and change signals. |
| [`transports.ts`](streams/transports.ts.md)         | The only place a stream client opens a WebSocket or an EventSource: every message is reported to the platform… |

## Imports from

- [`src/frontend/lib/client/`](../client.md)
- [`src/frontend/lib/client/api/`](api.md)
- [`src/frontend/lib/client/http/`](http.md)
- [`src/frontend/lib/client/state/`](state.md)
- [`src/frontend/lib/domain/`](../domain.md)

## Imported by

- [`src/frontend/lib/client/`](../client.md)
- [`src/frontend/lib/client/state/`](state.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConnectionState`](streams/connection.ts.md#interface-ConnectionState) | type | ×5 | ×7 |  | `src/frontend/lib/client/streams/connection.ts:12` |
| [`syncCursorReady`](streams/changes.ts.md#interface-syncCursorReady) | function | ×5 | ×5 | Resolve once the change feed knows the head it starts from, opening the feed if needed. | `src/frontend/lib/client/streams/changes.ts:109-115` |
| [`FactoryTopic`](streams/factoryChanges.ts.md#interface-FactoryTopic) | type | ×4 | ×6 | What a notice says changed; a wave goes by the first 8 characters of its id, a task and a session by the whole id. | `src/frontend/lib/client/streams/factoryChanges.ts:25-33` |
| [`observeThreadSocket`](streams/threadSocket.ts.md#interface-observeThreadSocket) | function | ×4 | ×4 | Watch the socket's traffic. With `hold` the socket also stays connected while no thread is subscribed. Returns the… | `src/frontend/lib/client/streams/threadSocket.ts:253-263` |
| [`observeFactoryChanges`](streams/factoryChanges.ts.md#interface-observeFactoryChanges) | function | ×3 | ×3 | Run `listener` after factory change notices and after each reopen following a drop, one run at a time. Returns the… | `src/frontend/lib/client/streams/factoryChanges.ts:88-101` |
| [`pacedRuns`](streams/pacedRuns.ts.md#interface-pacedRuns) | function | ×3 | ×3 | `run` paced by `restMs`, the least time between the end of a run and the next one, asked anew for each wait. | `src/frontend/lib/client/streams/pacedRuns.ts:16-52` |
| [`subscribeToChanges`](streams/changes.ts.md#interface-subscribeToChanges) | function | ×3 | ×5 | Subscribe to this user's change feed, to other devices' changes only unless `ownDevice`. Returns an unsubscribe… | `src/frontend/lib/client/streams/changes.ts:118-128` |
| [`watchCheckouts`](streams/fileWatch.ts.md#interface-watchCheckouts) | function | ×3 | ×3 | Call `onChange` with its path whenever the git state of a checkout in `checkouts` (absolute folders) changes: its… | `src/frontend/lib/client/streams/fileWatch.ts:200-215` |
| [`BrowserPage`](streams/threadBrowser.ts.md#interface-BrowserPage) | interface | ×2 | ×3 | A page the agent has open in its browser; the stream shows the active one. | `src/frontend/lib/client/streams/threadBrowser.ts:42-47` |
| [`BrowserStatus`](streams/threadBrowser.ts.md#interface-BrowserStatus) | interface | ×2 | ×4 | Who controls the browser, as genai-host reports it on open and on every change. | `src/frontend/lib/client/streams/threadBrowser.ts:21-31` |
| [`NOTICE_REST_MS`](streams/pacedRuns.ts.md#interface-NOTICE_REST_MS) | constant | ×2 | ×2 | The least time between the end of a read and the next one a factory notice causes. | `src/frontend/lib/client/streams/pacedRuns.ts:5` |
| [`isThreadSocketOpen`](streams/threadSocket.ts.md#interface-isThreadSocketOpen) | function | ×2 | ×3 | Whether `threads_changed` frames arrive now: a change made while the socket is not open is announced to nobody here. | `src/frontend/lib/client/streams/threadSocket.ts:229-231` |
| [`subscribeToCanvasMutationBatches`](streams/canvas.ts.md#interface-subscribeToCanvasMutationBatches) | function | ×2 | ×2 | Subscribe to one canvas's gapless batch feed after `sinceRevision` (the snapshot's revision). `onConnectionState`… | `src/frontend/lib/client/streams/canvas.ts:120-149` |
| [`BrowserConnection`](streams/threadBrowser.ts.md#interface-BrowserConnection) | interface | ×1 | ×3 |  | `src/frontend/lib/client/streams/threadBrowser.ts:68-72` |
| [`BrowserFrame`](streams/threadBrowser.ts.md#interface-BrowserFrame) | interface | ×1 | ×1 | One screencast frame: a base64 JPEG of the page at its device size in CSS pixels. | `src/frontend/lib/client/streams/threadBrowser.ts:34-39` |
| [`BrowserInput`](streams/threadBrowser.ts.md#interface-BrowserInput) | type | ×1 | ×2 | Owner input in page coordinates, the shapes agent-browser's stream takes. | `src/frontend/lib/client/streams/threadBrowser.ts:58-63` |
| [`BrowserPageCopy`](streams/threadBrowser.ts.md#interface-BrowserPageCopy) | interface | ×1 | ×1 | The shown page's address and `sessionStorage`: what a copy of it in another browser starts from. | `src/frontend/lib/client/streams/threadBrowser.ts:50-53` |
| [`MouseButton`](streams/threadBrowser.ts.md#interface-MouseButton) | type | ×1 | ×1 |  | `src/frontend/lib/client/streams/threadBrowser.ts:55` |
| [`PacedRuns`](streams/pacedRuns.ts.md#interface-PacedRuns) | interface | ×1 | ×1 | Asks for runs of one function, never two at a time and at least a rest apart. | `src/frontend/lib/client/streams/pacedRuns.ts:8-13` |
| [`ThreadBrowserSession`](streams/threadBrowser.ts.md#interface-ThreadBrowserSession) | interface | ×1 | ×1 |  | `src/frontend/lib/client/streams/threadBrowser.ts:84-97` |
| [`connectionState`](streams/connection.ts.md#interface-connectionState) | function | ×1 | ×1 | The worst state among streams with subscribers, `open` when none has any. | `src/frontend/lib/client/streams/connection.ts:74-78` |
| [`openThreadBrowser`](streams/threadBrowser.ts.md#interface-openThreadBrowser) | function | ×1 | ×1 | Open `threadId`'s browser stream and keep it open, reconnecting, until `close()`. | `src/frontend/lib/client/streams/threadBrowser.ts:154-322` |
| [`subscribeConnectionState`](streams/connection.ts.md#interface-subscribeConnectionState) | function | ×1 | ×1 | Call `listener` whenever the aggregate `connectionState()` changes. Returns the unsubscribe. | `src/frontend/lib/client/streams/connection.ts:81-86` |
| [`subscribeThread`](streams/threadSocket.ts.md#interface-subscribeThread) | function | ×1 | ×1 | Watch one thread: subscribes it now or once connected. Returns the unsubscribe, which also forgets its cursor. | `src/frontend/lib/client/streams/threadSocket.ts:234-250` |
| [`watchFiles`](streams/fileWatch.ts.md#interface-watchFiles) | function | ×1 | ×1 | Follow the disk changes of absolute files and folders until the returned function is called. | `src/frontend/lib/client/streams/fileWatch.ts:177-191` |
| [`watchPlugin`](streams/pluginLive.ts.md#interface-watchPlugin) | function | ×1 | ×1 | Report the plugin's events to `onEvent` until the returned function is called. | `src/frontend/lib/client/streams/pluginLive.ts:20-39` |

**`ConnectionState`** · `src/frontend/lib/client/streams/connection.ts:12` · type · ×5 files · ×7 uses

```ts
export type ConnectionState
```

**`syncCursorReady`** · `src/frontend/lib/client/streams/changes.ts:109-115` · function · ×5 files · ×5 uses

```ts
export function syncCursorReady(): Promise<void>
```

Resolve once the change feed knows the head it starts from, opening the feed if needed.

- Await it before reading state that change events refresh: every change after the read then arrives as an event
- Resolves at once without EventSource (tests, server rendering), and after a failed or slow first connection

**`FactoryTopic`** · `src/frontend/lib/client/streams/factoryChanges.ts:25-33` · type · ×4 files · ×6 uses

```ts
export type FactoryTopic
```

What a notice says changed; a wave goes by the first 8 characters of its id, a task and a session by the whole id.

**`observeThreadSocket`** · `src/frontend/lib/client/streams/threadSocket.ts:253-263` · function · ×4 files · ×4 uses

```ts
export function observeThreadSocket(observer: SocketObserver, { hold = false }: { hold?: boolean } = {}): () => void
```

Watch the socket's traffic. With `hold` the socket also stays connected while no thread is subscribed. Returns the unobserve.

**`observeFactoryChanges`** · `src/frontend/lib/client/streams/factoryChanges.ts:88-101` · function · ×3 files · ×3 uses

```ts
export function observeFactoryChanges(listener: () => unknown, topics?: readonly FactoryTopic[]): () => void
```

Run `listener` after factory change notices and after each reopen following a drop, one run at a time. Returns the unobserve.

With `topics` it runs only after notices that hold one of them or that carry no topics, and after a reopen.

A listener that reads must return its promise: the next run waits for it and the rest after it. One that returns
undefined read nothing, so the next notice runs it at once.

**`pacedRuns`** · `src/frontend/lib/client/streams/pacedRuns.ts:16-52` · function · ×3 files · ×3 uses

```ts
export function pacedRuns(run: () => unknown, restMs: () => number): PacedRuns
```

`run` paced by `restMs`, the least time between the end of a run and the next one, asked anew for each wait.

**`subscribeToChanges`** · `src/frontend/lib/client/streams/changes.ts:118-128` · function · ×3 files · ×5 uses

```ts
export function subscribeToChanges(listener: Listener, { ownDevice = false }: { ownDevice?: boolean } = {}): () => void
```

Subscribe to this user's change feed, to other devices' changes only unless `ownDevice`. Returns an unsubscribe function.

**`watchCheckouts`** · `src/frontend/lib/client/streams/fileWatch.ts:200-215` · function · ×3 files · ×3 uses

```ts
export function watchCheckouts(checkouts: readonly string[], onChange: (path: string) => void, listeners: CheckoutListeners = {}): () => void
```

Call `onChange` with its path whenever the git state of a checkout in `checkouts` (absolute folders) changes: its changed files, commit or branches.

- Also called once per checkout when its watch runs and after a reconnect, since nobody saw the changes before
- A folder outside a git repository is never reported
- Further saves of changed files and checkouts the server does not watch are told only to `listeners`

**`BrowserPage`** · `src/frontend/lib/client/streams/threadBrowser.ts:42-47` · interface · ×2 files · ×3 uses

```ts
export interface BrowserPage
```

A page the agent has open in its browser; the stream shows the active one.

**`BrowserStatus`** · `src/frontend/lib/client/streams/threadBrowser.ts:21-31` · interface · ×2 files · ×4 uses

```ts
export interface BrowserStatus
```

Who controls the browser, as genai-host reports it on open and on every change.

**`NOTICE_REST_MS`** · `src/frontend/lib/client/streams/pacedRuns.ts:5` · constant · ×2 files · ×2 uses

```ts
export const NOTICE_REST_MS
```

The least time between the end of a read and the next one a factory notice causes.

**`isThreadSocketOpen`** · `src/frontend/lib/client/streams/threadSocket.ts:229-231` · function · ×2 files · ×3 uses

```ts
export function isThreadSocketOpen(): boolean
```

Whether `threads_changed` frames arrive now: a change made while the socket is not open is announced to nobody here.

**`subscribeToCanvasMutationBatches`** · `src/frontend/lib/client/streams/canvas.ts:120-149` · function · ×2 files · ×2 uses

```ts
export function subscribeToCanvasMutationBatches(
  endpoint: CanvasEndpoint,
  sinceRevision: number,
  onBatch: (batch: CanvasAcceptedBatch) => void,
  onConnectionState: (state: ConnectionState) => void,
  onResync: () => void,
): () => void
```

Subscribe to one canvas's gapless batch feed after `sinceRevision` (the snapshot's revision).
`onConnectionState` receives every change of this stream's connection state. Returns the unsubscribe.
`onResync` is called once, after this subscription ended: load the snapshot again and subscribe from its revision.

**`BrowserConnection`** · `src/frontend/lib/client/streams/threadBrowser.ts:68-72` · interface · ×1 files · ×3 uses

```ts
export interface BrowserConnection
```

**`BrowserFrame`** · `src/frontend/lib/client/streams/threadBrowser.ts:34-39` · interface · ×1 files · ×1 uses

```ts
export interface BrowserFrame
```

One screencast frame: a base64 JPEG of the page at its device size in CSS pixels.

**`BrowserInput`** · `src/frontend/lib/client/streams/threadBrowser.ts:58-63` · type · ×1 files · ×2 uses

```ts
export type BrowserInput
```

Owner input in page coordinates, the shapes agent-browser's stream takes.

**`BrowserPageCopy`** · `src/frontend/lib/client/streams/threadBrowser.ts:50-53` · interface · ×1 files · ×1 uses

```ts
export interface BrowserPageCopy
```

The shown page's address and `sessionStorage`: what a copy of it in another browser starts from.

**`MouseButton`** · `src/frontend/lib/client/streams/threadBrowser.ts:55` · type · ×1 files · ×1 uses

```ts
export type MouseButton
```

**`PacedRuns`** · `src/frontend/lib/client/streams/pacedRuns.ts:8-13` · interface · ×1 files · ×1 uses

```ts
export interface PacedRuns
```

Asks for runs of one function, never two at a time and at least a rest apart.

**`ThreadBrowserSession`** · `src/frontend/lib/client/streams/threadBrowser.ts:84-97` · interface · ×1 files · ×1 uses

```ts
export interface ThreadBrowserSession
```

**`connectionState`** · `src/frontend/lib/client/streams/connection.ts:74-78` · function · ×1 files · ×1 uses

```ts
export function connectionState(): ConnectionState
```

The worst state among streams with subscribers, `open` when none has any.

**`openThreadBrowser`** · `src/frontend/lib/client/streams/threadBrowser.ts:154-322` · function · ×1 files · ×1 uses

```ts
export function openThreadBrowser(threadId: string, listener: ThreadBrowserListener): ThreadBrowserSession
```

Open `threadId`'s browser stream and keep it open, reconnecting, until `close()`.

**`subscribeConnectionState`** · `src/frontend/lib/client/streams/connection.ts:81-86` · function · ×1 files · ×1 uses

```ts
export function subscribeConnectionState(listener: (state: ConnectionState) => void): () => void
```

Call `listener` whenever the aggregate `connectionState()` changes. Returns the unsubscribe.

**`subscribeThread`** · `src/frontend/lib/client/streams/threadSocket.ts:234-250` · function · ×1 files · ×1 uses

```ts
export function subscribeThread(threadId: ThreadId, subscriber: ThreadSubscriber): () => void
```

Watch one thread: subscribes it now or once connected. Returns the unsubscribe, which also forgets its cursor.

**`watchFiles`** · `src/frontend/lib/client/streams/fileWatch.ts:177-191` · function · ×1 files · ×1 uses

```ts
export function watchFiles({ files, folders }: WatchTargets): () => void
```

Follow the disk changes of absolute files and folders until the returned function is called.

- One lazy WebSocket per browser tab serves every registration. It opens on the first and closes after the last leaves
- A path held by several registrations is sent once and unwatched only when the last one leaves
- Each change goes to the `onFileChange` listeners, a folder watch reports the changed file inside it
- After a reconnect every watched path is reported once more, since writes during the outage were missed; not on the first open

**`watchPlugin`** · `src/frontend/lib/client/streams/pluginLive.ts:20-39` · function · ×1 files · ×1 uses

```ts
export function watchPlugin(slug: string, name: string, onEvent: (event: PluginEvent) => void): () => void
```

Report the plugin's events to `onEvent` until the returned function is called.
