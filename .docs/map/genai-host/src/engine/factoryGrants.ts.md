# `genai-host/src/engine/factoryGrants.ts`

Threads' grants on agent-factory's tool server (contract thread-supervisor, sections 1 and 3), held through the…

## Directory

- [`genai-host/src/engine/`](../engine.md)

## Imports

- [`genai-host/src/json.ts`](../json.ts.md)

## Imported by

- [`genai-host/src/engine/index.ts`](index.ts.md)
- [`genai-host/src/engine/roleDefinition.ts`](roleDefinition.ts.md)
- [`genai-host/src/engine/threadSetup.ts`](threadSetup.ts.md)
- [`genai-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryGrants`](#interface-FactoryGrants) | type | ×3 | ×3 |  | `genai-host/src/engine/factoryGrants.ts:50-60` |
| [`ThreadGrant`](#interface-ThreadGrant) | type | ×3 | ×5 | A thread's tool grant, bound with `engineSession`, the engine's id of the thread (default `session`). A gigachad… | `genai-host/src/engine/factoryGrants.ts:48` |
| [`createFactoryGrants`](#interface-createFactoryGrants) | function | ×2 | ×2 | Factory grants over `runCli`, recording each bound grant in `statePath` (in memory without one). | `genai-host/src/engine/factoryGrants.ts:69-109` |
| [`FACTORY_GRANTS_FILE`](#interface-FACTORY_GRANTS_FILE) | constant | ×1 | ×1 | The file name of genai-host's record of the factory grants it bound, kept in the tool server's state dir. | `genai-host/src/engine/factoryGrants.ts:36` |
| [`FACTORY_SERVER`](#interface-FACTORY_SERVER) | constant | ×1 | ×4 | The server name a role lists under `serverTools` for agent-factory's tool server, and its MCP entry's name. | `genai-host/src/engine/factoryGrants.ts:33` |
| [`callFactoryCli`](#interface-callFactoryCli) | function | ×1 | ×1 | Run `factory &lt;action> '&lt;params>' --call` and answer its `result`. | `genai-host/src/engine/factoryGrants.ts:147-172` |
| [`FactoryCli`](#interface-FactoryCli) | type | ×0 | ×0 | Runs one factory action and answers its `result`; a refusal or broken CLI throws an `EngineError`. | `genai-host/src/engine/factoryGrants.ts:42` |

<a id="interface-FactoryGrants"></a>

**`FactoryGrants`** · `genai-host/src/engine/factoryGrants.ts:50-60` · type · ×3 files · ×3 uses

```ts
export type FactoryGrants
```

<a id="interface-ThreadGrant"></a>

**`ThreadGrant`** · `genai-host/src/engine/factoryGrants.ts:48` · type · ×3 files · ×5 uses

```ts
export type ThreadGrant
```

A thread's tool grant, bound with `engineSession`, the engine's id of the thread (default `session`). A gigachad
`ToolGrant` is one too: its tool server needs no engine id and ignores it.

<a id="interface-createFactoryGrants"></a>

**`createFactoryGrants`** · `genai-host/src/engine/factoryGrants.ts:69-109` · function · ×2 files · ×2 uses

```ts
export function createFactoryGrants(runCli: FactoryCli = callFactoryCli, statePath?: string): FactoryGrants
```

Factory grants over `runCli`, recording each bound grant in `statePath` (in memory without one).

<a id="interface-FACTORY_GRANTS_FILE"></a>

**`FACTORY_GRANTS_FILE`** · `genai-host/src/engine/factoryGrants.ts:36` · constant · ×1 files · ×1 uses

```ts
export const FACTORY_GRANTS_FILE
```

The file name of genai-host's record of the factory grants it bound, kept in the tool server's state dir.

<a id="interface-FACTORY_SERVER"></a>

**`FACTORY_SERVER`** · `genai-host/src/engine/factoryGrants.ts:33` · constant · ×1 files · ×4 uses

```ts
export const FACTORY_SERVER
```

The server name a role lists under `serverTools` for agent-factory's tool server, and its MCP entry's name.

<a id="interface-callFactoryCli"></a>

**`callFactoryCli`** · `genai-host/src/engine/factoryGrants.ts:147-172` · function · ×1 files · ×1 uses

```ts
export async function callFactoryCli(action: string, params: Record<string, unknown>): Promise<unknown>
```

Run `factory <action> '<params>' --call` and answer its `result`.

<a id="interface-FactoryCli"></a>

**`FactoryCli`** · `genai-host/src/engine/factoryGrants.ts:42` · type · ×0 files · ×0 uses

```ts
export type FactoryCli
```

Runs one factory action and answers its `result`; a refusal or broken CLI throws an `EngineError`.
