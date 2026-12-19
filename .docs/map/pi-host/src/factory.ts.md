# `pi-host/src/factory.ts`

Runs the external agent-factory CLI once per request behind POST /factory/call and GET /factory/actions.

Consumes:
- factory CLI (AGENT_FACTORY_CLI or PATH)

Provides:
- handleFactory

Invariants:
- origin session is passed only via PI_SESSION_ID env
- No factory state or logic in pi-host

## Directory

- [`pi-host/src/`](../src.md)

## Imports

- [`pi-host/src/json.ts`](json.ts.md)

## Imported by

- [`pi-host/src/server.ts`](server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`handleFactory`](#interface-handleFactory) | function | ×1 | ×1 | Route a factory request, undefined when the route is not a factory one. | `pi-host/src/factory.ts:181-187` |
| [`FACTORY_PLUGIN_SOURCE`](#interface-FACTORY_PLUGIN_SOURCE) | constant | ×0 | ×0 | Where the factory comes from. It is a package of its own, not part of this repo. | `pi-host/src/factory.ts:21` |

<a id="interface-handleFactory"></a>

**`handleFactory`** · `pi-host/src/factory.ts:181-187` · function · ×1 files · ×1 uses

```ts
export async function handleFactory(request: Request, url: URL): Promise<Response | undefined>
```

Route a factory request, undefined when the route is not a factory one.

<a id="interface-FACTORY_PLUGIN_SOURCE"></a>

**`FACTORY_PLUGIN_SOURCE`** · `pi-host/src/factory.ts:21` · constant · ×0 files · ×0 uses

```ts
export const FACTORY_PLUGIN_SOURCE
```

Where the factory comes from. It is a package of its own, not part of this repo.
