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
| [`watchCheckouts`](#interface-watchCheckouts) | function | ×3 | ×3 | Call `onChange` with its path whenever the git state of a checkout in `checkouts` (absolute folders) changes: its… | `src/frontend/lib/client/streams/fileWatch.ts:200-215` |
| [`watchFiles`](#interface-watchFiles) | function | ×1 | ×1 | Follow the disk changes of absolute files and folders until the returned function is called. | `src/frontend/lib/client/streams/fileWatch.ts:177-191` |
| [`WatchTargets`](#interface-WatchTargets) | interface | ×0 | ×0 | What one registration watches: absolute files and folders, a folder covers every file below it. | `src/frontend/lib/client/streams/fileWatch.ts:14-17` |
| [`fileWatchConnection`](#interface-fileWatchConnection) | constant | ×0 | ×0 | The file watch socket's connection state. | `src/frontend/lib/client/streams/fileWatch.ts:138` |

<a id="interface-watchCheckouts"></a>

**`watchCheckouts`** · `src/frontend/lib/client/streams/fileWatch.ts:200-215` · function · ×3 files · ×3 uses

```ts
export function watchCheckouts(checkouts: readonly string[], onChange: (path: string) => void, listeners: CheckoutListeners = {}): () => void
```

Call `onChange` with its path whenever the git state of a checkout in `checkouts` (absolute folders) changes: its changed files, commit or branches.

- Also called once per checkout when its watch runs and after a reconnect, since nobody saw the changes before
- A folder outside a git repository is never reported
- Further saves of changed files and checkouts the server does not watch are told only to `listeners`

<a id="interface-watchFiles"></a>

**`watchFiles`** · `src/frontend/lib/client/streams/fileWatch.ts:177-191` · function · ×1 files · ×1 uses

```ts
export function watchFiles({ files, folders }: WatchTargets): () => void
```

Follow the disk changes of absolute files and folders until the returned function is called.

- One lazy WebSocket per browser tab serves every registration. It opens on the first and closes after the last leaves
- A path held by several registrations is sent once and unwatched only when the last one leaves
- Each change goes to the `onFileChange` listeners, a folder watch reports the changed file inside it
- After a reconnect every watched path is reported once more, since writes during the outage were missed; not on the first open

<a id="interface-WatchTargets"></a>

**`WatchTargets`** · `src/frontend/lib/client/streams/fileWatch.ts:14-17` · interface · ×0 files · ×0 uses

```ts
export interface WatchTargets
```

What one registration watches: absolute files and folders, a folder covers every file below it.

<a id="interface-fileWatchConnection"></a>

**`fileWatchConnection`** · `src/frontend/lib/client/streams/fileWatch.ts:138` · constant · ×0 files · ×0 uses

```ts
export const fileWatchConnection: ConnectionStateSource
```

The file watch socket's connection state.
