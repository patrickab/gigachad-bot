# `pi-host/src/engine/factoryGrants.ts`

Issues, binds and revokes threads' grants on agent-factory's tool server via the factory CLI, recording bound grants.

Wraps `factory grants.issue|grants.bind|grants.revoke '<json>' --call`. The CLI cannot tell a grant's tools, so each grant bound here is recorded with its session, tools and a hash of its MCP entry; the thread setup refresh asks that record whether a thread's factory grant still matches its role.

Consumes:
- factory CLI (AGENT_FACTORY_CLI else `factory`) actions grants.issue, grants.bind, grants.revoke
- the record's path from the caller (server.ts: beside tool-server.json)

Provides:
- createFactoryGrants(runCli, statePath?): issue -> ToolGrant, boundTools(mcpServer), revokeSession
- callFactoryCli, FACTORY_SERVER ("factory", also the MCP entry's name), FACTORY_GRANTS_FILE ("factory-grants.json")

Invariants:
- The CLI offers only issue, bind and revoke (grant or session); none changes a bound token's tools
- Bind of a second grant to an already-bound session is accepted; revoke by session drops every token of the session
- The record holds no token: an MCP entry is named by a sha256 of its url and sorted headers
- revokeSession runs the CLI only for a session with a recorded grant
- The record belongs in the tool state dir of its pi-host: development and production each keep their own; without statePath it is in memory only (tests)

State:
- factory-grants.json beside tool-server.json ($GIGACHAD_TOOLS_STATE_DIR, else pi-host's state dir): [{grant, session, entry, tools}], read on first use, rewritten whole (temp+rename, 0600) after each bind/revoke

Facts:
- Grants bound before the record existed have unknown tools: the refresh replaces such a grant once

## Directory

- [`pi-host/src/engine/`](../engine.md)

## Imports

- [`pi-host/src/json.ts`](../json.ts.md)

## Imported by

- [`pi-host/src/engine/index.ts`](index.ts.md)
- [`pi-host/src/engine/roleDefinition.ts`](roleDefinition.ts.md)
- [`pi-host/src/engine/threadSetup.ts`](threadSetup.ts.md)
- [`pi-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryGrants`](#interface-FactoryGrants) | type | ×3 | ×5 |  | `pi-host/src/engine/factoryGrants.ts:41-48` |
| [`createFactoryGrants`](#interface-createFactoryGrants) | function | ×3 | ×3 | Factory grants over `runCli`, recording each bound grant in `statePath` (in memory without one). | `pi-host/src/engine/factoryGrants.ts:59-93` |
| [`FACTORY_SERVER`](#interface-FACTORY_SERVER) | constant | ×2 | ×5 | The server name a role lists under `serverTools` for agent-factory's tool server, and its MCP entry's name. | `pi-host/src/engine/factoryGrants.ts:29` |
| [`FACTORY_GRANTS_FILE`](#interface-FACTORY_GRANTS_FILE) | constant | ×1 | ×1 | The file name of pi-host's record of the factory grants it bound, kept in the tool server's state dir. | `pi-host/src/engine/factoryGrants.ts:32` |
| [`callFactoryCli`](#interface-callFactoryCli) | function | ×1 | ×1 | Run `factory &lt;action> '&lt;params>' --call` and answer its `result`. | `pi-host/src/engine/factoryGrants.ts:156-181` |
| [`FactoryCli`](#interface-FactoryCli) | type | ×0 | ×0 | Runs one factory action and answers its `result`; a refusal or broken CLI throws an `EngineError`. | `pi-host/src/engine/factoryGrants.ts:39` |

<a id="interface-FactoryGrants"></a>

**`FactoryGrants`** · `pi-host/src/engine/factoryGrants.ts:41-48` · type · ×3 files · ×5 uses

```ts
export type FactoryGrants
```

<a id="interface-createFactoryGrants"></a>

**`createFactoryGrants`** · `pi-host/src/engine/factoryGrants.ts:59-93` · function · ×3 files · ×3 uses

```ts
export function createFactoryGrants(runCli: FactoryCli = callFactoryCli, statePath?: string): FactoryGrants
```

Factory grants over `runCli`, recording each bound grant in `statePath` (in memory without one).

<a id="interface-FACTORY_SERVER"></a>

**`FACTORY_SERVER`** · `pi-host/src/engine/factoryGrants.ts:29` · constant · ×2 files · ×5 uses

```ts
export const FACTORY_SERVER
```

The server name a role lists under `serverTools` for agent-factory's tool server, and its MCP entry's name.

<a id="interface-FACTORY_GRANTS_FILE"></a>

**`FACTORY_GRANTS_FILE`** · `pi-host/src/engine/factoryGrants.ts:32` · constant · ×1 files · ×1 uses

```ts
export const FACTORY_GRANTS_FILE
```

The file name of pi-host's record of the factory grants it bound, kept in the tool server's state dir.

<a id="interface-callFactoryCli"></a>

**`callFactoryCli`** · `pi-host/src/engine/factoryGrants.ts:156-181` · function · ×1 files · ×1 uses

```ts
export async function callFactoryCli(action: string, params: Record<string, unknown>): Promise<unknown>
```

Run `factory <action> '<params>' --call` and answer its `result`.

<a id="interface-FactoryCli"></a>

**`FactoryCli`** · `pi-host/src/engine/factoryGrants.ts:39` · type · ×0 files · ×0 uses

```ts
export type FactoryCli
```

Runs one factory action and answers its `result`; a refusal or broken CLI throws an `EngineError`.
