# `src/frontend/lib/backend/syncStream.ts`

?

## Directory

- [`src/frontend/lib/backend/`](../backend.md)

## Imports

- [`src/frontend/lib/backend/config.ts`](config.ts.md)
- [`src/frontend/lib/backend/deviceId.ts`](deviceId.ts.md)

## Imported by

- [`src/frontend/contexts/StartupReadContext.tsx`](../../contexts/StartupReadContext.tsx.md)
- [`src/frontend/features/editor/architecture/useArchitectureView.ts`](../../features/editor/architecture/useArchitectureView.ts.md)
- [`src/frontend/features/editor/useWorkbenchEditor.ts`](../../features/editor/useWorkbenchEditor.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/hooks/useRootFileDocument.ts`](../../hooks/useRootFileDocument.ts.md)
- [`src/frontend/lib/backend/fileEvents.ts`](fileEvents.ts.md)
- [`src/frontend/lib/backend/resources.ts`](resources.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`syncCursorReady`](#interface-syncCursorReady) | function | ×5 | ×5 | Resolve once the change feed knows the head it starts from, opening the feed if needed. | `src/frontend/lib/backend/syncStream.ts:108-115` |
| [`subscribeToChanges`](#interface-subscribeToChanges) | function | ×4 | ×6 | Subscribe to this user's change feed, to other devices' changes only unless `ownDevice`. Returns an unsubscribe… | `src/frontend/lib/backend/syncStream.ts:118-126` |
| [`ChangeEvent`](#interface-ChangeEvent) | interface | ×1 | ×1 |  | `src/frontend/lib/backend/syncStream.ts:6-16` |

<a id="interface-syncCursorReady"></a>

**`syncCursorReady`** · `src/frontend/lib/backend/syncStream.ts:108-115` · function · ×5 files · ×5 uses

```ts
export function syncCursorReady(): Promise<void>
```

Resolve once the change feed knows the head it starts from, opening the feed if needed.

- Await it before reading state that change events refresh: every change after the read then arrives as an event
- Resolves at once without EventSource (tests, server rendering), and after a failed or slow first connection

<a id="interface-subscribeToChanges"></a>

**`subscribeToChanges`** · `src/frontend/lib/backend/syncStream.ts:118-126` · function · ×4 files · ×6 uses

```ts
export function subscribeToChanges(listener: Listener, { ownDevice = false }: { ownDevice?: boolean } = {}): () => void
```

Subscribe to this user's change feed, to other devices' changes only unless `ownDevice`. Returns an unsubscribe function.

<a id="interface-ChangeEvent"></a>

**`ChangeEvent`** · `src/frontend/lib/backend/syncStream.ts:6-16` · interface · ×1 files · ×1 uses

```ts
export interface ChangeEvent
```
