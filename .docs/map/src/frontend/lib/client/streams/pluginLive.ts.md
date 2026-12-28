# `src/frontend/lib/client/streams/pluginLive.ts`

Tells an open plugin page when its data or its files changed, and keeps the plugin's server running.

Consumes:
- The backend's live socket of one plugin

Provides:
- `changed` when the plugin's data should be read again, `reload` when its page should be loaded again

Invariants:
- The socket has to stay open while the page is shown, because it is what keeps the plugin's server running

Facts:
- A reconnect after a drop reports `changed`, never `reload`: new plugin files during an outage are not noticed by it
- Each open page has its own socket

## Directory

- [`src/frontend/lib/client/streams/`](../streams.md)

## Imports

- [`src/frontend/lib/client/streams/connection.ts`](connection.ts.md)
- [`src/frontend/lib/client/streams/transports.ts`](transports.ts.md)
- [`src/frontend/lib/client/urls.ts`](../urls.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`watchPlugin`](#interface-watchPlugin) | function | ×1 | ×1 | Report the plugin's events to `onEvent` until the returned function is called, after a reconnect a `changed`. | `src/frontend/lib/client/streams/pluginLive.ts:19-38` |
| [`PluginEvent`](#interface-PluginEvent) | type | ×0 | ×0 | `changed`: the plugin's data changed. `reload`: its files did, so its page has to load again. | `src/frontend/lib/client/streams/pluginLive.ts:7` |

<a id="interface-watchPlugin"></a>

**`watchPlugin`** · `src/frontend/lib/client/streams/pluginLive.ts:19-38` · function · ×1 files · ×1 uses

```ts
export function watchPlugin(slug: string, name: string, onEvent: (event: PluginEvent) => void): () => void
```

Report the plugin's events to `onEvent` until the returned function is called, after a reconnect a `changed`.

<a id="interface-PluginEvent"></a>

**`PluginEvent`** · `src/frontend/lib/client/streams/pluginLive.ts:7` · type · ×0 files · ×0 uses

```ts
export type PluginEvent
```

`changed`: the plugin's data changed. `reload`: its files did, so its page has to load again.
