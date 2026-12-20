# `src/frontend/lib/client/streams/fileWatch.ts`

The file watch socket (`WS /api/files/watch`): disk files the open views follow, announced through…

## Directory

- [`src/frontend/lib/client/streams/`](../streams.md)

## Imports

- [`src/frontend/lib/client/state/fileEvents.ts`](../state/fileEvents.ts.md)
- [`src/frontend/lib/client/streams/connection.ts`](connection.ts.md)
- [`src/frontend/lib/client/urls.ts`](../urls.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`watchFiles`](#interface-watchFiles) | function | ×1 | ×1 | Follow the disk changes of absolute files and folders until the returned function is called. | `src/frontend/lib/client/streams/fileWatch.ts:126-140` |
| [`WatchTargets`](#interface-WatchTargets) | interface | ×0 | ×0 | What one registration watches: absolute files and folders, a folder covers every file below it. | `src/frontend/lib/client/streams/fileWatch.ts:10-13` |
| [`fileWatchConnection`](#interface-fileWatchConnection) | constant | ×0 | ×0 | The file watch socket's connection state. | `src/frontend/lib/client/streams/fileWatch.ts:98` |

<a id="interface-watchFiles"></a>

**`watchFiles`** · `src/frontend/lib/client/streams/fileWatch.ts:126-140` · function · ×1 files · ×1 uses

```ts
export function watchFiles({ files, folders }: WatchTargets): () => void
```

Follow the disk changes of absolute files and folders until the returned function is called.

- One lazy WebSocket per browser tab serves every registration. It opens on the first and closes after the last leaves
- A path held by several registrations is sent once and unwatched only when the last one leaves
- Each change goes to the `onFileChange` listeners, a folder watch reports the changed file inside it
- After a reconnect every watched path is reported once more, since writes during the outage were missed; not on the first open

<a id="interface-WatchTargets"></a>

**`WatchTargets`** · `src/frontend/lib/client/streams/fileWatch.ts:10-13` · interface · ×0 files · ×0 uses

```ts
export interface WatchTargets
```

What one registration watches: absolute files and folders, a folder covers every file below it.

<a id="interface-fileWatchConnection"></a>

**`fileWatchConnection`** · `src/frontend/lib/client/streams/fileWatch.ts:98` · constant · ×0 files · ×0 uses

```ts
export const fileWatchConnection: ConnectionStateSource
```

The file watch socket's connection state.
