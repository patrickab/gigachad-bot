# `src/frontend/lib/client/streams/changes.ts`

The change feed (SSE `/sync/stream`): every change to the user's documents and assets, resumed from the last applied…

## Directory

- [`src/frontend/lib/client/streams/`](../streams.md)

## Imports

- [`src/frontend/lib/client/http/deviceId.ts`](../http/deviceId.ts.md)
- [`src/frontend/lib/client/setup.ts`](../setup.ts.md)
- [`src/frontend/lib/client/streams/connection.ts`](connection.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)
- [`src/frontend/lib/client/state/fileEvents.ts`](../state/fileEvents.ts.md)
- [`src/frontend/lib/client/state/resources.ts`](../state/resources.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`syncCursorReady`](#interface-syncCursorReady) | function | ×5 | ×5 | Resolve once the change feed knows the head it starts from, opening the feed if needed. | `src/frontend/lib/client/streams/changes.ts:111-117` |
| [`subscribeToChanges`](#interface-subscribeToChanges) | function | ×4 | ×6 | Subscribe to this user's change feed, to other devices' changes only unless `ownDevice`. Returns an unsubscribe… | `src/frontend/lib/client/streams/changes.ts:120-130` |
| [`ChangeEvent`](#interface-ChangeEvent) | interface | ×1 | ×1 |  | `src/frontend/lib/client/streams/changes.ts:12-22` |
| [`changeFeedConnection`](#interface-changeFeedConnection) | constant | ×0 | ×0 | The change feed's connection state. | `src/frontend/lib/client/streams/changes.ts:99` |

<a id="interface-syncCursorReady"></a>

**`syncCursorReady`** · `src/frontend/lib/client/streams/changes.ts:111-117` · function · ×5 files · ×5 uses

```ts
export function syncCursorReady(): Promise<void>
```

Resolve once the change feed knows the head it starts from, opening the feed if needed.

- Await it before reading state that change events refresh: every change after the read then arrives as an event
- Resolves at once without EventSource (tests, server rendering), and after a failed or slow first connection

<a id="interface-subscribeToChanges"></a>

**`subscribeToChanges`** · `src/frontend/lib/client/streams/changes.ts:120-130` · function · ×4 files · ×6 uses

```ts
export function subscribeToChanges(listener: Listener, { ownDevice = false }: { ownDevice?: boolean } = {}): () => void
```

Subscribe to this user's change feed, to other devices' changes only unless `ownDevice`. Returns an unsubscribe function.

<a id="interface-ChangeEvent"></a>

**`ChangeEvent`** · `src/frontend/lib/client/streams/changes.ts:12-22` · interface · ×1 files · ×1 uses

```ts
export interface ChangeEvent
```

<a id="interface-changeFeedConnection"></a>

**`changeFeedConnection`** · `src/frontend/lib/client/streams/changes.ts:99` · constant · ×0 files · ×0 uses

```ts
export const changeFeedConnection: ConnectionStateSource
```

The change feed's connection state.
