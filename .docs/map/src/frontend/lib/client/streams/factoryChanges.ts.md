# `src/frontend/lib/client/streams/factoryChanges.ts`

The page's one WebSocket to the backend's factory change notices (`WS /api/factory/changes`,…

## Directory

- [`src/frontend/lib/client/streams/`](../streams.md)

## Imports

- [`src/frontend/lib/client/streams/connection.ts`](connection.ts.md)
- [`src/frontend/lib/client/urls.ts`](../urls.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`observeFactoryChanges`](#interface-observeFactoryChanges) | function | ×4 | ×4 | Run `listener` after factory change notices and after each reopen following a drop, one run at a time. Returns the… | `src/frontend/lib/client/streams/factoryChanges.ts:97-104` |
| [`factoryChangesConnection`](#interface-factoryChangesConnection) | constant | ×0 | ×0 | The factory notice socket's connection state. | `src/frontend/lib/client/streams/factoryChanges.ts:54` |

<a id="interface-observeFactoryChanges"></a>

**`observeFactoryChanges`** · `src/frontend/lib/client/streams/factoryChanges.ts:97-104` · function · ×4 files · ×4 uses

```ts
export function observeFactoryChanges(listener: () => unknown): () => void
```

Run `listener` after factory change notices and after each reopen following a drop, one run at a time. Returns the unobserve.

A listener that reads must return its promise: the next run waits for it.

<a id="interface-factoryChangesConnection"></a>

**`factoryChangesConnection`** · `src/frontend/lib/client/streams/factoryChanges.ts:54` · constant · ×0 files · ×0 uses

```ts
export const factoryChangesConnection: ConnectionStateSource
```

The factory notice socket's connection state.
