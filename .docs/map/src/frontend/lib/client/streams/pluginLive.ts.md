# `src/frontend/lib/client/streams/pluginLive.ts`

The live socket of one open plugin page (`WS /api/plugins/{slug}/{name}/live`): it keeps the plugin's server running…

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
| [`watchPlugin`](#interface-watchPlugin) | function | ×1 | ×1 | Report the plugin's events to `onEvent` until the returned function is called. | `src/frontend/lib/client/streams/pluginLive.ts:19-39` |
| [`PluginEvent`](#interface-PluginEvent) | type | ×0 | ×0 |  | `src/frontend/lib/client/streams/pluginLive.ts:7` |

<a id="interface-watchPlugin"></a>

**`watchPlugin`** · `src/frontend/lib/client/streams/pluginLive.ts:19-39` · function · ×1 files · ×1 uses

```ts
export function watchPlugin(slug: string, name: string, onEvent: (event: PluginEvent) => void): () => void
```

Report the plugin's events to `onEvent` until the returned function is called.

<a id="interface-PluginEvent"></a>

**`PluginEvent`** · `src/frontend/lib/client/streams/pluginLive.ts:7` · type · ×0 files · ×0 uses

```ts
export type PluginEvent
```
