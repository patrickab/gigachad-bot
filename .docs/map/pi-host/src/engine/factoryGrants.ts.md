# `pi-host/src/engine/factoryGrants.ts`

Threads' grants on agent-factory's tool server (contract thread-supervisor, sections 1 and 3), held through the…

## Directory

- [`pi-host/src/engine/`](../engine.md)

## Imports

- [`pi-host/src/json.ts`](../json.ts.md)

## Imported by

- [`pi-host/src/engine/index.ts`](index.ts.md)
- [`pi-host/src/engine/roleDefinition.ts`](roleDefinition.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryGrants`](#interface-FactoryGrants) | type | ×2 | ×4 |  | `pi-host/src/engine/factoryGrants.ts:30-35` |
| [`createFactoryGrants`](#interface-createFactoryGrants) | function | ×2 | ×2 | Factory grants over `runCli`, remembering each session a grant was bound to. | `pi-host/src/engine/factoryGrants.ts:38-64` |
| [`FACTORY_SERVER`](#interface-FACTORY_SERVER) | constant | ×1 | ×4 | The server name a role lists under `serverTools` for agent-factory's tool server. | `pi-host/src/engine/factoryGrants.ts:22` |
| [`FactoryCli`](#interface-FactoryCli) | type | ×0 | ×0 | Runs one factory action and answers its `result`; a refusal or broken CLI throws an `EngineError`. | `pi-host/src/engine/factoryGrants.ts:28` |
| [`callFactoryCli`](#interface-callFactoryCli) | function | ×0 | ×0 | Run `factory &lt;action> '&lt;params>' --call` and answer its `result`. | `pi-host/src/engine/factoryGrants.ts:77-102` |

<a id="interface-FactoryGrants"></a>

**`FactoryGrants`** · `pi-host/src/engine/factoryGrants.ts:30-35` · type · ×2 files · ×4 uses

```ts
export type FactoryGrants
```

<a id="interface-createFactoryGrants"></a>

**`createFactoryGrants`** · `pi-host/src/engine/factoryGrants.ts:38-64` · function · ×2 files · ×2 uses

```ts
export function createFactoryGrants(runCli: FactoryCli = callFactoryCli): FactoryGrants
```

Factory grants over `runCli`, remembering each session a grant was bound to.

<a id="interface-FACTORY_SERVER"></a>

**`FACTORY_SERVER`** · `pi-host/src/engine/factoryGrants.ts:22` · constant · ×1 files · ×4 uses

```ts
export const FACTORY_SERVER
```

The server name a role lists under `serverTools` for agent-factory's tool server.

<a id="interface-FactoryCli"></a>

**`FactoryCli`** · `pi-host/src/engine/factoryGrants.ts:28` · type · ×0 files · ×0 uses

```ts
export type FactoryCli
```

Runs one factory action and answers its `result`; a refusal or broken CLI throws an `EngineError`.

<a id="interface-callFactoryCli"></a>

**`callFactoryCli`** · `pi-host/src/engine/factoryGrants.ts:77-102` · function · ×0 files · ×0 uses

```ts
export async function callFactoryCli(action: string, params: Record<string, unknown>): Promise<unknown>
```

Run `factory <action> '<params>' --call` and answer its `result`.
