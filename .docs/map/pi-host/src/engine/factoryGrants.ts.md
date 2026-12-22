# `pi-host/src/engine/factoryGrants.ts`

Issues, binds and revokes threads' grants on agent-factory's tool server via the factory CLI, recording bound grants.

Wraps `factory grants.issue|grants.bind|grants.revoke '<json>' --call`. The CLI cannot tell a grant's tools and the engine's definition is never read back, so each grant bound here is recorded with its session, tools and MCP entry (token included); the turn-start refresh hands a thread its recorded entry again when its tools still match the place.

Consumes:
- factory CLI (AGENT_FACTORY_CLI else `factory`) actions grants.issue, grants.bind, grants.revoke
- the record's path from the caller (server.ts: beside tool-server.json)

Provides:
- createFactoryGrants(runCli, statePath?): issue -> ToolGrant, latestBound(session) -> {mcpServer, tools} | undefined, revokeSession
- callFactoryCli, FACTORY_SERVER ("factory", also the MCP entry's name), FACTORY_GRANTS_FILE ("factory-grants.json")
- writeAtomically(path, content): temp file + rename, mode 0600; also used by threadSetup.ts's config version store

Invariants:
- The CLI offers only issue, bind and revoke (grant or session); none changes a bound token's tools
- The record holds tokens (in mcpServer): file mode 0600, written whole; tokens never go into logs or error messages (a malformed issue answer names only its field names)
- latestBound answers the last recorded grant of the session that has an mcpServer; records written before entries were kept have none, so their thread gets one fresh grant at its next config change
- revokeSession runs the CLI only for a session with a recorded grant, and drops all of that session's records
- The record belongs in the tool state dir of its pi-host; without statePath it is in memory only (tests)

State:
- factory-grants.json beside tool-server.json: [{grant, session, tools, mcpServer?}] (older records may carry an unused `entry` hash), read on first use, rewritten whole (temp+rename, 0600) after each bind/revoke

## Directory

- [`pi-host/src/engine/`](../engine.md)

## Imports

- [`pi-host/src/json.ts`](../json.ts.md)

## Imported by

- [`pi-host/src/engine/index.ts`](index.ts.md)
- [`pi-host/src/engine/piThreads.ts`](piThreads.ts.md)
- [`pi-host/src/engine/roleDefinition.ts`](roleDefinition.ts.md)
- [`pi-host/src/engine/threadSetup.ts`](threadSetup.ts.md)
- [`pi-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryGrants`](#interface-FactoryGrants) | type | ×3 | ×3 |  | `pi-host/src/engine/factoryGrants.ts:45-52` |
| [`createFactoryGrants`](#interface-createFactoryGrants) | function | ×2 | ×2 | Factory grants over `runCli`, recording each bound grant in `statePath` (in memory without one). | `pi-host/src/engine/factoryGrants.ts:66-100` |
| [`writeAtomically`](#interface-writeAtomically) | function | ×2 | ×2 | Write `content` to `path` whole (temp file, then rename) and readable by its owner only. | `pi-host/src/engine/factoryGrants.ts:146-150` |
| [`FACTORY_GRANTS_FILE`](#interface-FACTORY_GRANTS_FILE) | constant | ×1 | ×1 | The file name of pi-host's record of the factory grants it bound, kept in the tool server's state dir. | `pi-host/src/engine/factoryGrants.ts:36` |
| [`FACTORY_SERVER`](#interface-FACTORY_SERVER) | constant | ×1 | ×4 | The server name a role lists under `serverTools` for agent-factory's tool server, and its MCP entry's name. | `pi-host/src/engine/factoryGrants.ts:33` |
| [`callFactoryCli`](#interface-callFactoryCli) | function | ×1 | ×1 | Run `factory &lt;action> '&lt;params>' --call` and answer its `result`. | `pi-host/src/engine/factoryGrants.ts:164-189` |
| [`FactoryCli`](#interface-FactoryCli) | type | ×0 | ×0 | Runs one factory action and answers its `result`; a refusal or broken CLI throws an `EngineError`. | `pi-host/src/engine/factoryGrants.ts:43` |

<a id="interface-FactoryGrants"></a>

**`FactoryGrants`** · `pi-host/src/engine/factoryGrants.ts:45-52` · type · ×3 files · ×3 uses

```ts
export type FactoryGrants
```

<a id="interface-createFactoryGrants"></a>

**`createFactoryGrants`** · `pi-host/src/engine/factoryGrants.ts:66-100` · function · ×2 files · ×2 uses

```ts
export function createFactoryGrants(runCli: FactoryCli = callFactoryCli, statePath?: string): FactoryGrants
```

Factory grants over `runCli`, recording each bound grant in `statePath` (in memory without one).

<a id="interface-writeAtomically"></a>

**`writeAtomically`** · `pi-host/src/engine/factoryGrants.ts:146-150` · function · ×2 files · ×2 uses

```ts
export async function writeAtomically(path: string, content: string): Promise<void>
```

Write `content` to `path` whole (temp file, then rename) and readable by its owner only.

<a id="interface-FACTORY_GRANTS_FILE"></a>

**`FACTORY_GRANTS_FILE`** · `pi-host/src/engine/factoryGrants.ts:36` · constant · ×1 files · ×1 uses

```ts
export const FACTORY_GRANTS_FILE
```

The file name of pi-host's record of the factory grants it bound, kept in the tool server's state dir.

<a id="interface-FACTORY_SERVER"></a>

**`FACTORY_SERVER`** · `pi-host/src/engine/factoryGrants.ts:33` · constant · ×1 files · ×4 uses

```ts
export const FACTORY_SERVER
```

The server name a role lists under `serverTools` for agent-factory's tool server, and its MCP entry's name.

<a id="interface-callFactoryCli"></a>

**`callFactoryCli`** · `pi-host/src/engine/factoryGrants.ts:164-189` · function · ×1 files · ×1 uses

```ts
export async function callFactoryCli(action: string, params: Record<string, unknown>): Promise<unknown>
```

Run `factory <action> '<params>' --call` and answer its `result`.

<a id="interface-FactoryCli"></a>

**`FactoryCli`** · `pi-host/src/engine/factoryGrants.ts:43` · type · ×0 files · ×0 uses

```ts
export type FactoryCli
```

Runs one factory action and answers its `result`; a refusal or broken CLI throws an `EngineError`.
