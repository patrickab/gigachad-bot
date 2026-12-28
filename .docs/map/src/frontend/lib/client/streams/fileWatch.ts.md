# `src/frontend/lib/client/streams/fileWatch.ts`

Follows disk changes of the files, folders and git checkouts open views show, over one WebSocket.

Views register the paths they show. File and folder changes are announced as file events, where every interested editor and list listens; checkout reports go to the listeners of that checkout.

Consumes:
- The backend's file watch socket, which takes the whole watch set in one frame and reports changed paths and checkout states

Provides:
- Change announcements through `state/fileEvents.ts`
- Callbacks per watched git checkout: its git state changed, a changed file was saved again, or the server does not watch it
- The socket's connection state

Invariants:
- Paths are absolute, and a folder covers the files below it
- A path stays watched until its last registration is released

State:
- Holder counts per path, checkout registrations, unwatched checkouts, the open socket and the last sent set, in module memory

Facts:
- After a reconnect every watched path is announced once, a folder by its own path, since changes during the outage were missed
- The watch set is sent before the reconnect is reported, but the server does not confirm it: a re-read can run before the server watches again
- The server says once per connection that it does not watch a checkout, so it is remembered and told to listeners that join later
- A reader of an unwatched checkout has to poll it itself
- Registrations within 50 ms go out as one frame

## Directory

- [`src/frontend/lib/client/streams/`](../streams.md)

## Imports

- [`src/frontend/lib/client/state/fileEvents.ts`](../state/fileEvents.ts.md)
- [`src/frontend/lib/client/streams/connection.ts`](connection.ts.md)
- [`src/frontend/lib/client/streams/transports.ts`](transports.ts.md)
- [`src/frontend/lib/client/urls.ts`](../urls.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`watchCheckouts`](#interface-watchCheckouts) | function | ×3 | ×3 | Call `onChange` with its path whenever the git state of a checkout in `checkouts` (absolute folders) changes: its… | `src/frontend/lib/client/streams/fileWatch.ts:182-197` |
| [`watchFiles`](#interface-watchFiles) | function | ×1 | ×1 | Announce disk changes of files and folders to the `onFileChange` listeners until the returned function is called. A… | `src/frontend/lib/client/streams/fileWatch.ts:161-175` |
| [`WatchTargets`](#interface-WatchTargets) | interface | ×0 | ×0 | Absolute paths; a folder covers every file below it. | `src/frontend/lib/client/streams/fileWatch.ts:9-12` |
| [`fileWatchConnection`](#interface-fileWatchConnection) | constant | ×0 | ×0 |  | `src/frontend/lib/client/streams/fileWatch.ts:127` |

<a id="interface-watchCheckouts"></a>

**`watchCheckouts`** · `src/frontend/lib/client/streams/fileWatch.ts:182-197` · function · ×3 files · ×3 uses

```ts
export function watchCheckouts(checkouts: readonly string[], onChange: (path: string) => void, listeners: CheckoutListeners = {}): () => void
```

Call `onChange` with its path whenever the git state of a checkout in `checkouts` (absolute folders) changes: its changed
files, commit or branches. Also once per checkout when its watch starts and after a reconnect. A folder outside a git
repository is never reported. Returns the unwatch.

<a id="interface-watchFiles"></a>

**`watchFiles`** · `src/frontend/lib/client/streams/fileWatch.ts:161-175` · function · ×1 files · ×1 uses

```ts
export function watchFiles({ files, folders }: WatchTargets): () => void
```

Announce disk changes of files and folders to the `onFileChange` listeners until the returned function is called. A
change in a folder names the changed file. After a reconnect every watched path is announced once, a folder by its own.

<a id="interface-WatchTargets"></a>

**`WatchTargets`** · `src/frontend/lib/client/streams/fileWatch.ts:9-12` · interface · ×0 files · ×0 uses

```ts
export interface WatchTargets
```

Absolute paths; a folder covers every file below it.

<a id="interface-fileWatchConnection"></a>

**`fileWatchConnection`** · `src/frontend/lib/client/streams/fileWatch.ts:127` · constant · ×0 files · ×0 uses

```ts
export const fileWatchConnection: ConnectionStateSource
```
