# `src/frontend/lib/client/streams`

The frontend's live connections to the backend, which report changes and agent activity as they happen.

Open views follow other devices (every loaded page counts as one, so other tabs too), running agents, files and git checkouts on disk and the agent factory (which runs coding agents in the background) through these connections; a few reads are still polled, such as a running factory task's timeline and a thread's code workspace. Some carry the new data itself, such as canvas edits, thread events or browser images; others only say that something changed, and the listener reads it again.

Except for the agent browser's stream, each one supplies how to open its connection and, where it needs them, the order of its positions, its retry delays and how long it outlives its last subscriber, and `connection.ts` does the rest: it opens on the first subscriber, retries after a drop, closes after the last one leaves and combines all states into the connection state the app shows. The backend sends a heartbeat every 15 seconds, and `connection.ts` also counts a connection as dropped when it stays silent although life is expected: it never opened, or it sent a heartbeat before. After a drop, a stream that knows its last position resumes from there; one without a position tells its subscribers to read their state again. The thread socket keeps a position per thread, because many threads share its one connection. A signed-in user's canvases share one socket too, but there each canvas subscription is a stream of its own on the shared core. File and folder changes are not handed to the views that watch a path but announced as file events in the neighbouring `state` directory, while git checkout reports go to that checkout's listeners. The WebSockets and EventSources are opened through `transports.ts`, which reports every received message to the platform for the performance records before the stream gets it; after a dropped server-sent event stream it also moves later streams and requests to a fresh browser connection.

## Boundaries

- A stream on the shared reconnect core reports a broken connection to it and never reconnects by itself
- A stream opens its WebSocket or EventSource through `transports.ts`, else its messages are missing from the performance records
- A stream on the shared core tells it of every message it receives, as the helpers of `transports.ts` that take its link do, else a connection that falls silent is not noticed (`connection.ts`)
- The agent browser's stream stays off the shared core, so a browser that fails to start does not mark the whole app as offline
- Views share a thread through `src/frontend/lib/client/state/liveThread.ts`: the thread socket takes one subscriber per thread

## Where to change

- Change retry timing, resuming after a drop, when a silent connection is given up or when the app counts as offline: `src/frontend/lib/client/streams/connection.ts`
- Fix agent thread events lost or repeated after a reconnect: `src/frontend/lib/client/streams/threadSocket.ts`
- Fix a view that misses changes made on another device: `src/frontend/lib/client/streams/changes.ts`
- Change how often factory views re-read while a factory is busy: `src/frontend/lib/client/streams/factoryChanges.ts`, `src/frontend/lib/client/streams/pacedRuns.ts`

## Parent

- [`src/frontend/lib/client/`](../client.md)

## Contents

| Name                                                | Description |
| --------------------------------------------------- | --- |
| [`canvas.ts`](streams/canvas.ts.md)                 | Streams the accepted edits of canvases to their editors, without gaps after a reconnect. |
| [`changes.ts`](streams/changes.ts.md)               | Streams changes to the user's documents, assets, mounts and settings, so open views follow other pages and devices. |
| [`connection.ts`](streams/connection.ts.md)         | The shared reconnect logic of the frontend's live streams, and the app-wide connection state. |
| [`factoryChanges.ts`](streams/factoryChanges.ts.md) | Tells factory views over one WebSocket when the factory's state changed, so they re-read instead of polling. |
| [`fileWatch.ts`](streams/fileWatch.ts.md)           | Follows disk changes of the files, folders and git checkouts open views show, over one WebSocket. |
| [`pacedRuns.ts`](streams/pacedRuns.ts.md)           | Paces a repeated read that change notices trigger: never two at once, and a rest between them. |
| [`pluginLive.ts`](streams/pluginLive.ts.md)         | Tells an open plugin page when its data or its files changed, and keeps the plugin's server running. |
| [`threadBrowser.ts`](streams/threadBrowser.ts.md)   | Streams the web browser an agent uses as live images and sends the user's mouse and keyboard input to it. |
| [`threadSocket.ts`](streams/threadSocket.ts.md)     | The page's one WebSocket for agent threads, carrying live events of watched threads and change signals. |
| [`transports.ts`](streams/transports.ts.md)         | Opens the WebSockets and server-sent event streams of the frontend's live connections and parses their JSON. |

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
| [`syncCursorReady`](streams/changes.ts.md#interface-syncCursorReady) | function | ×9 | ×9 | Resolves once the change feed delivers every later change. Await it before reading state that change events refresh, or… | `src/frontend/lib/client/streams/changes.ts:97-103` |
| [`ConnectionState`](streams/connection.ts.md#interface-ConnectionState) | type | ×5 | ×7 |  | `src/frontend/lib/client/streams/connection.ts:6` |
| [`FactoryTopic`](streams/factoryChanges.ts.md#interface-FactoryTopic) | type | ×4 | ×6 | What a notice says changed; a wave goes by the first 8 characters of its id, a task and a session by the whole id. | `src/frontend/lib/client/streams/factoryChanges.ts:12-20` |
| [`subscribeToChanges`](streams/changes.ts.md#interface-subscribeToChanges) | function | ×4 | ×7 | Hear of the changes other devices make, with `ownDevice` also of this device's own. Returns the unsubscribe. | `src/frontend/lib/client/streams/changes.ts:106-115` |
| [`watchCheckouts`](streams/fileWatch.ts.md#interface-watchCheckouts) | function | ×4 | ×4 | Call `onChange` with its path whenever the git state of a checkout in `checkouts` (absolute folders) changes: its… | `src/frontend/lib/client/streams/fileWatch.ts:160-175` |
| [`isThreadSocketOpen`](streams/threadSocket.ts.md#interface-isThreadSocketOpen) | function | ×3 | ×3 | Whether changes are heard now: one made while the socket is not open is announced to nobody here. | `src/frontend/lib/client/streams/threadSocket.ts:190-192` |
| [`observeFactoryChanges`](streams/factoryChanges.ts.md#interface-observeFactoryChanges) | function | ×3 | ×3 | Run `listener` after each change notice, with `topics` only after those that may concern one of them, and after a… | `src/frontend/lib/client/streams/factoryChanges.ts:49-62` |
| [`observeThreadSocket`](streams/threadSocket.ts.md#interface-observeThreadSocket) | function | ×3 | ×3 | Hear of changes in any thread while a thread is watched, with `hold` also otherwise. Returns the unobserve. | `src/frontend/lib/client/streams/threadSocket.ts:214-224` |
| [`pacedRuns`](streams/pacedRuns.ts.md#interface-pacedRuns) | function | ×3 | ×3 | `run` with at least `restMs` between the end of a run and the next one. A run that answers undefined did nothing and… | `src/frontend/lib/client/streams/pacedRuns.ts:14-50` |
| [`BrowserPage`](streams/threadBrowser.ts.md#interface-BrowserPage) | interface | ×2 | ×3 | A page the agent has open in its browser; the stream shows the active one. | `src/frontend/lib/client/streams/threadBrowser.ts:32-37` |
| [`BrowserStatus`](streams/threadBrowser.ts.md#interface-BrowserStatus) | interface | ×2 | ×4 | Whether a browser runs and who controls it. | `src/frontend/lib/client/streams/threadBrowser.ts:11-21` |
| [`NOTICE_REST_MS`](streams/pacedRuns.ts.md#interface-NOTICE_REST_MS) | constant | ×2 | ×2 | The rest between two reads of factory state: each takes seconds and starts a process on the host. | `src/frontend/lib/client/streams/pacedRuns.ts:4` |
| [`BrowserConnection`](streams/threadBrowser.ts.md#interface-BrowserConnection) | interface | ×1 | ×3 |  | `src/frontend/lib/client/streams/threadBrowser.ts:58-62` |
| [`BrowserFrame`](streams/threadBrowser.ts.md#interface-BrowserFrame) | interface | ×1 | ×1 | One screencast frame: a base64 JPEG of the page at its device size in CSS pixels. | `src/frontend/lib/client/streams/threadBrowser.ts:24-29` |
| [`BrowserInput`](streams/threadBrowser.ts.md#interface-BrowserInput) | type | ×1 | ×2 | Owner input in page coordinates. | `src/frontend/lib/client/streams/threadBrowser.ts:48-53` |
| [`BrowserPageCopy`](streams/threadBrowser.ts.md#interface-BrowserPageCopy) | interface | ×1 | ×1 | The shown page's address and `sessionStorage`: what a copy of it in another browser starts from. | `src/frontend/lib/client/streams/threadBrowser.ts:40-43` |
| [`ChangeEvent`](streams/changes.ts.md#interface-ChangeEvent) | interface | ×1 | ×1 |  | `src/frontend/lib/client/streams/changes.ts:8-17` |
| [`MouseButton`](streams/threadBrowser.ts.md#interface-MouseButton) | type | ×1 | ×1 |  | `src/frontend/lib/client/streams/threadBrowser.ts:45` |
| [`PacedRuns`](streams/pacedRuns.ts.md#interface-PacedRuns) | interface | ×1 | ×1 |  | `src/frontend/lib/client/streams/pacedRuns.ts:6-11` |
| [`SocketObserver`](streams/threadSocket.ts.md#interface-SocketObserver) | interface | ×1 | ×1 | Hears what changes in any thread. | `src/frontend/lib/client/streams/threadSocket.ts:25-34` |
| [`ThreadBrowserSession`](streams/threadBrowser.ts.md#interface-ThreadBrowserSession) | interface | ×1 | ×1 |  | `src/frontend/lib/client/streams/threadBrowser.ts:74-86` |
| [`connectionState`](streams/connection.ts.md#interface-connectionState) | function | ×1 | ×1 | The worst state among streams with subscribers, `open` when none has any. | `src/frontend/lib/client/streams/connection.ts:94-98` |
| [`openThreadBrowser`](streams/threadBrowser.ts.md#interface-openThreadBrowser) | function | ×1 | ×1 | Follow the browser of `threadId`, reconnecting until `close()` or a refusal. | `src/frontend/lib/client/streams/threadBrowser.ts:132-300` |
| [`subscribeConnectionState`](streams/connection.ts.md#interface-subscribeConnectionState) | function | ×1 | ×1 | Call `listener` whenever `connectionState()` changes. Returns the unsubscribe. | `src/frontend/lib/client/streams/connection.ts:101-106` |
| [`subscribeThread`](streams/threadSocket.ts.md#interface-subscribeThread) | function | ×1 | ×1 | Watch one thread, in place of its earlier subscriber. Returns the unsubscribe, after which a new watch reloads it. | `src/frontend/lib/client/streams/threadSocket.ts:195-211` |
| [`subscribeToCanvasMutationBatches`](streams/canvas.ts.md#interface-subscribeToCanvasMutationBatches) | function | ×1 | ×1 | Receive every batch of a canvas after `sinceRevision` (the snapshot's revision) once and in order. Returns the… | `src/frontend/lib/client/streams/canvas.ts:117-146` |
| [`watchFiles`](streams/fileWatch.ts.md#interface-watchFiles) | function | ×1 | ×1 | Announce disk changes of files and folders to the `onFileChange` listeners until the returned function is called. A… | `src/frontend/lib/client/streams/fileWatch.ts:139-153` |
| [`watchPlugin`](streams/pluginLive.ts.md#interface-watchPlugin) | function | ×1 | ×1 | Report the plugin's events to `onEvent` until the returned function is called, after a reconnect a `changed`. | `src/frontend/lib/client/streams/pluginLive.ts:14-20` |

**`syncCursorReady`** · `src/frontend/lib/client/streams/changes.ts:97-103` · function · ×9 files · ×9 uses

```ts
export function syncCursorReady(): Promise<void>
```

Resolves once the change feed delivers every later change. Await it before reading state that change events refresh, or
a change made during the read is missed. It never rejects, and resolves after a few seconds also without a connection.

**`ConnectionState`** · `src/frontend/lib/client/streams/connection.ts:6` · type · ×5 files · ×7 uses

```ts
export type ConnectionState
```

**`FactoryTopic`** · `src/frontend/lib/client/streams/factoryChanges.ts:12-20` · type · ×4 files · ×6 uses

```ts
export type FactoryTopic
```

What a notice says changed; a wave goes by the first 8 characters of its id, a task and a session by the whole id.

**`subscribeToChanges`** · `src/frontend/lib/client/streams/changes.ts:106-115` · function · ×4 files · ×7 uses

```ts
export function subscribeToChanges(listener: Listener, { ownDevice = false }: { ownDevice?: boolean } = {}): () => void
```

Hear of the changes other devices make, with `ownDevice` also of this device's own. Returns the unsubscribe.

**`watchCheckouts`** · `src/frontend/lib/client/streams/fileWatch.ts:160-175` · function · ×4 files · ×4 uses

```ts
export function watchCheckouts(checkouts: readonly string[], onChange: (path: string) => void, listeners: CheckoutListeners = {}): () => void
```

Call `onChange` with its path whenever the git state of a checkout in `checkouts` (absolute folders) changes: its changed
files, commit or branches. Also once per checkout when its watch starts and after a reconnect. A folder outside a git
repository is never reported. Returns the unwatch.

**`isThreadSocketOpen`** · `src/frontend/lib/client/streams/threadSocket.ts:190-192` · function · ×3 files · ×3 uses

```ts
export function isThreadSocketOpen(): boolean
```

Whether changes are heard now: one made while the socket is not open is announced to nobody here.

**`observeFactoryChanges`** · `src/frontend/lib/client/streams/factoryChanges.ts:49-62` · function · ×3 files · ×3 uses

```ts
export function observeFactoryChanges(listener: () => unknown, topics?: readonly FactoryTopic[]): () => void
```

Run `listener` after each change notice, with `topics` only after those that may concern one of them, and after a
reconnect. Returns the unobserve.

A listener that reads must return its promise: runs never overlap and rest in between, so notices meanwhile become one
run. One that returns undefined read nothing, and the next notice runs it at once.

**`observeThreadSocket`** · `src/frontend/lib/client/streams/threadSocket.ts:214-224` · function · ×3 files · ×3 uses

```ts
export function observeThreadSocket(observer: SocketObserver, { hold = false }: { hold?: boolean } = {}): () => void
```

Hear of changes in any thread while a thread is watched, with `hold` also otherwise. Returns the unobserve.

**`pacedRuns`** · `src/frontend/lib/client/streams/pacedRuns.ts:14-50` · function · ×3 files · ×3 uses

```ts
export function pacedRuns(run: () => unknown, restMs: () => number): PacedRuns
```

`run` with at least `restMs` between the end of a run and the next one. A run that answers undefined did nothing and takes no rest.

**`BrowserPage`** · `src/frontend/lib/client/streams/threadBrowser.ts:32-37` · interface · ×2 files · ×3 uses

```ts
export interface BrowserPage
```

A page the agent has open in its browser; the stream shows the active one.

**`BrowserStatus`** · `src/frontend/lib/client/streams/threadBrowser.ts:11-21` · interface · ×2 files · ×4 uses

```ts
export interface BrowserStatus
```

Whether a browser runs and who controls it.

**`NOTICE_REST_MS`** · `src/frontend/lib/client/streams/pacedRuns.ts:4` · constant · ×2 files · ×2 uses

```ts
export const NOTICE_REST_MS
```

The rest between two reads of factory state: each takes seconds and starts a process on the host.

**`BrowserConnection`** · `src/frontend/lib/client/streams/threadBrowser.ts:58-62` · interface · ×1 files · ×3 uses

```ts
export interface BrowserConnection
```

**`BrowserFrame`** · `src/frontend/lib/client/streams/threadBrowser.ts:24-29` · interface · ×1 files · ×1 uses

```ts
export interface BrowserFrame
```

One screencast frame: a base64 JPEG of the page at its device size in CSS pixels.

**`BrowserInput`** · `src/frontend/lib/client/streams/threadBrowser.ts:48-53` · type · ×1 files · ×2 uses

```ts
export type BrowserInput
```

Owner input in page coordinates.

**`BrowserPageCopy`** · `src/frontend/lib/client/streams/threadBrowser.ts:40-43` · interface · ×1 files · ×1 uses

```ts
export interface BrowserPageCopy
```

The shown page's address and `sessionStorage`: what a copy of it in another browser starts from.

**`ChangeEvent`** · `src/frontend/lib/client/streams/changes.ts:8-17` · interface · ×1 files · ×1 uses

```ts
export interface ChangeEvent
```

**`MouseButton`** · `src/frontend/lib/client/streams/threadBrowser.ts:45` · type · ×1 files · ×1 uses

```ts
export type MouseButton
```

**`PacedRuns`** · `src/frontend/lib/client/streams/pacedRuns.ts:6-11` · interface · ×1 files · ×1 uses

```ts
export interface PacedRuns
```

**`SocketObserver`** · `src/frontend/lib/client/streams/threadSocket.ts:25-34` · interface · ×1 files · ×1 uses

```ts
export interface SocketObserver
```

Hears what changes in any thread.

**`ThreadBrowserSession`** · `src/frontend/lib/client/streams/threadBrowser.ts:74-86` · interface · ×1 files · ×1 uses

```ts
export interface ThreadBrowserSession
```

**`connectionState`** · `src/frontend/lib/client/streams/connection.ts:94-98` · function · ×1 files · ×1 uses

```ts
export function connectionState(): ConnectionState
```

The worst state among streams with subscribers, `open` when none has any.

**`openThreadBrowser`** · `src/frontend/lib/client/streams/threadBrowser.ts:132-300` · function · ×1 files · ×1 uses

```ts
export function openThreadBrowser(threadId: string, listener: ThreadBrowserListener): ThreadBrowserSession
```

Follow the browser of `threadId`, reconnecting until `close()` or a refusal.

**`subscribeConnectionState`** · `src/frontend/lib/client/streams/connection.ts:101-106` · function · ×1 files · ×1 uses

```ts
export function subscribeConnectionState(listener: (state: ConnectionState) => void): () => void
```

Call `listener` whenever `connectionState()` changes. Returns the unsubscribe.

**`subscribeThread`** · `src/frontend/lib/client/streams/threadSocket.ts:195-211` · function · ×1 files · ×1 uses

```ts
export function subscribeThread(threadId: ThreadId, subscriber: ThreadSubscriber): () => void
```

Watch one thread, in place of its earlier subscriber. Returns the unsubscribe, after which a new watch reloads it.

**`subscribeToCanvasMutationBatches`** · `src/frontend/lib/client/streams/canvas.ts:117-146` · function · ×1 files · ×1 uses

```ts
export function subscribeToCanvasMutationBatches(
  endpoint: CanvasEndpoint,
  sinceRevision: number,
  onBatch: (batch: CanvasAcceptedBatch) => void,
  onConnectionState: (state: ConnectionState) => void,
  onResync: () => void,
): () => void
```

Receive every batch of a canvas after `sinceRevision` (the snapshot's revision) once and in order. Returns the unsubscribe.
`onResync` says that the server no longer holds those batches and that this subscription ended: load the snapshot again
and subscribe from its revision.

**`watchFiles`** · `src/frontend/lib/client/streams/fileWatch.ts:139-153` · function · ×1 files · ×1 uses

```ts
export function watchFiles({ files, folders }: WatchTargets): () => void
```

Announce disk changes of files and folders to the `onFileChange` listeners until the returned function is called. A
change in a folder names the changed file. After a reconnect every watched path is announced once, a folder by its own.

**`watchPlugin`** · `src/frontend/lib/client/streams/pluginLive.ts:14-20` · function · ×1 files · ×1 uses

```ts
export function watchPlugin(slug: string, name: string, onEvent: (event: PluginEvent) => void): () => void
```

Report the plugin's events to `onEvent` until the returned function is called, after a reconnect a `changed`.
