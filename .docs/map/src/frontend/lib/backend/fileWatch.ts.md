# `src/frontend/lib/backend/fileWatch.ts`

?

## Directory

- [`src/frontend/lib/backend/`](../backend.md)

## Imports

- [`src/frontend/lib/backend/fileEvents.ts`](fileEvents.ts.md)
- [`src/frontend/lib/backend/urls.ts`](urls.ts.md)

## Imported by

- [`src/frontend/hooks/useFollowFiles.ts`](../../hooks/useFollowFiles.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`watchFiles`](#interface-watchFiles) | function | ×1 | ×1 | Follow the disk changes of absolute files and folders until the returned function is called. | `src/frontend/lib/backend/fileWatch.ts:124-138` |
| [`WatchTargets`](#interface-WatchTargets) | interface | ×0 | ×0 | What one registration watches: absolute files and folders, a folder covers every file below it. | `src/frontend/lib/backend/fileWatch.ts:7-10` |

<a id="interface-watchFiles"></a>

**`watchFiles`** · `src/frontend/lib/backend/fileWatch.ts:124-138` · function · ×1 files · ×1 uses

```ts
export function watchFiles({ files, folders }: WatchTargets): () => void
```

Follow the disk changes of absolute files and folders until the returned function is called.

- One lazy WebSocket per browser tab serves every registration. It opens on the first and closes after the last leaves
- A path held by several registrations is sent once and unwatched only when the last one leaves
- Each change goes to the `onFileChange` listeners, a folder watch reports the changed file inside it
- After a reconnect every watched path is reported once more, since writes during the outage were missed

<a id="interface-WatchTargets"></a>

**`WatchTargets`** · `src/frontend/lib/backend/fileWatch.ts:7-10` · interface · ×0 files · ×0 uses

```ts
export interface WatchTargets
```

What one registration watches: absolute files and folders, a folder covers every file below it.
