# `src/frontend/lib/client/api/plugins.ts`

Backend calls that list a project's plugins, load a plugin's page and run its actions.

Consumes:
- Backend routes under `/api/plugins`

Provides:
- Plugins grouped by project slug, a plugin's page, and an action's JSON result

Facts:
- Running an action starts the plugin's server when it is not running
- An action's result is untyped, the caller has to check it
- An action's failure carries the plugin's own message in the `ApiError`

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PluginEntry`](#interface-PluginEntry) | type | ×1 | ×1 |  | `src/frontend/lib/client/api/plugins.ts:5` |
| [`callPluginAction`](#interface-callPluginAction) | function | ×1 | ×1 | The JSON result of `action`; a failure rejects with an `ApiError` that carries the plugin's message. | `src/frontend/lib/client/api/plugins.ts:18-21` |
| [`listPlugins`](#interface-listPlugins) | function | ×1 | ×1 | The plugins of every project that has one, by project slug. | `src/frontend/lib/client/api/plugins.ts:9-11` |
| [`loadPluginPage`](#interface-loadPluginPage) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/plugins.ts:13-15` |
| [`PluginPage`](#interface-PluginPage) | type | ×0 | ×0 |  | `src/frontend/lib/client/api/plugins.ts:6` |

<a id="interface-PluginEntry"></a>

**`PluginEntry`** · `src/frontend/lib/client/api/plugins.ts:5` · type · ×1 files · ×1 uses

```ts
export type PluginEntry
```

<a id="interface-callPluginAction"></a>

**`callPluginAction`** · `src/frontend/lib/client/api/plugins.ts:18-21` · function · ×1 files · ×1 uses

```ts
export async function callPluginAction(slug: string, name: string, action: string, input: Record<string, unknown> = {}): Promise<unknown>
```

The JSON result of `action`; a failure rejects with an `ApiError` that carries the plugin's message.

<a id="interface-listPlugins"></a>

**`listPlugins`** · `src/frontend/lib/client/api/plugins.ts:9-11` · function · ×1 files · ×1 uses

```ts
export async function listPlugins(signal?: AbortSignal): Promise<Record<string, PluginEntry[]>>
```

The plugins of every project that has one, by project slug.

<a id="interface-loadPluginPage"></a>

**`loadPluginPage`** · `src/frontend/lib/client/api/plugins.ts:13-15` · function · ×1 files · ×1 uses

```ts
export function loadPluginPage(slug: string, name: string, signal?: AbortSignal): Promise<PluginPage>
```

<a id="interface-PluginPage"></a>

**`PluginPage`** · `src/frontend/lib/client/api/plugins.ts:6` · type · ×0 files · ×0 uses

```ts
export type PluginPage
```
