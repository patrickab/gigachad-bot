# `src/frontend/lib/client/streams/changes.ts`

Streams changes to the user's documents, assets and mounts, so open views follow other devices.

The backend numbers each change. The page starts at the newest number and resumes from the last one it saw, so after a reconnect it gets the latest missed change of each resource.

Consumes:
- The backend's `/api/sync/stream` event stream
- The device id, to recognise this device's own writes

Provides:
- Subscriptions to other devices' changes, optionally with this device's own
- A promise that resolves once the feed knows where it starts

Invariants:
- State that change events refresh is read only after `syncCursorReady`, or a change between read and start is missed

State:
- One shared connection with the last sequence number, in module memory

Facts:
- This device's own writes are filtered out by default
- If the first connection fails or names no start within 5 s, waiting reads go on and the next connection replays the latest change of each resource
- A resumed connection ignores the announced head, because it still owes the replay up to it
- Without EventSource (tests, server rendering) the promise resolves at once and subscriptions do nothing

## Directory

- [`src/frontend/lib/client/streams/`](../streams.md)

## Imports

- [`src/frontend/lib/client/http/deviceId.ts`](../http/deviceId.ts.md)
- [`src/frontend/lib/client/setup.ts`](../setup.ts.md)
- [`src/frontend/lib/client/streams/connection.ts`](connection.ts.md)
- [`src/frontend/lib/client/streams/transports.ts`](transports.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)
- [`src/frontend/lib/client/state/fileEvents.ts`](../state/fileEvents.ts.md)
- [`src/frontend/lib/client/state/resources.ts`](../state/resources.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`syncCursorReady`](#interface-syncCursorReady) | function | ×5 | ×5 | Resolves once the change feed delivers every later change. Await it before reading state that change events refresh, or… | `src/frontend/lib/client/streams/changes.ts:101-107` |
| [`subscribeToChanges`](#interface-subscribeToChanges) | function | ×3 | ×5 | Hear of the changes other devices make, with `ownDevice` also of this device's own. Returns the unsubscribe. | `src/frontend/lib/client/streams/changes.ts:110-119` |
| [`ChangeEvent`](#interface-ChangeEvent) | interface | ×0 | ×0 |  | `src/frontend/lib/client/streams/changes.ts:7-16` |

<a id="interface-syncCursorReady"></a>

**`syncCursorReady`** · `src/frontend/lib/client/streams/changes.ts:101-107` · function · ×5 files · ×5 uses

```ts
export function syncCursorReady(): Promise<void>
```

Resolves once the change feed delivers every later change. Await it before reading state that change events refresh, or
a change made during the read is missed. It never rejects, and resolves after a few seconds also without a connection.

<a id="interface-subscribeToChanges"></a>

**`subscribeToChanges`** · `src/frontend/lib/client/streams/changes.ts:110-119` · function · ×3 files · ×5 uses

```ts
export function subscribeToChanges(listener: Listener, { ownDevice = false }: { ownDevice?: boolean } = {}): () => void
```

Hear of the changes other devices make, with `ownDevice` also of this device's own. Returns the unsubscribe.

<a id="interface-ChangeEvent"></a>

**`ChangeEvent`** · `src/frontend/lib/client/streams/changes.ts:7-16` · interface · ×0 files · ×0 uses

```ts
export interface ChangeEvent
```
