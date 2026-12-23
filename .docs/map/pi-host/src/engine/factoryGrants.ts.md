# `pi-host/src/engine/factoryGrants.ts`

Issues, binds and revokes threads' grants on agent-factory's tool server via the factory CLI, recording bound grants.

Wraps `factory grants.issue|grants.bind|grants.revoke '<json>' --call`. The CLI cannot tell a grant's tools and the engine's definition is never read back, so each grant bound here is recorded with its session, tools and MCP entry (token included); the turn-start refresh hands a thread its recorded entry again when its tools still match the place. A moved thread (its Pi session id differs from its thread id) binds with that Pi session id as `engineSession` (contract factory-pi-engine).

Consumes:
- factory CLI (AGENT_FACTORY_CLI else `factory`) actions grants.issue, grants.bind {grant, session, engineSession?}, grants.revoke
- the record's path from the caller (server.ts: beside tool-server.json)
- json.ts jsonFileRecord for the record file (lazy load, ordered whole writes, mode 0600)

Provides:
- createFactoryGrants(runCli, statePath?): issue -> ThreadGrant, latestBound(session, engineSession?) -> {mcpServer, tools} | undefined, revokeSession
- ThreadGrant: a ToolGrant whose bind takes (session, engineSession?); gigachad ToolGrants fit it and ignore engineSession
- callFactoryCli, FACTORY_SERVER ("factory", also the MCP entry's name), FACTORY_GRANTS_FILE ("factory-grants.json")

Invariants:
- The CLI offers only issue, bind and revoke (grant or session); none changes a bound token's tools
- The record holds tokens (in mcpServer): file mode 0600, written whole; tokens never go into logs or error messages (a malformed issue answer names only its field names)
- bind sends and records engineSession only when it is given and differs from session; equal ids bind and record as before
- latestBound answers the last recorded grant of the session that has an mcpServer and whose engine session (recorded engineSession, else its session) equals the one asked for (default session); so a moved thread's grant recorded without engineSession is not current and the refresh binds a new one
- Records written before entries were kept have no mcpServer, so their thread gets one fresh grant at its next config change
- revokeSession runs the CLI only for a session with a recorded grant, and drops all of that session's records; it revokes by the gigachad thread id
- The record's array is changed in place (push, splice): concurrent changes all act on the one loaded array
- The record belongs in the tool state dir of its pi-host; without statePath it is in memory only (tests)

State:
- factory-grants.json beside tool-server.json: [{grant, session, engineSession?, tools, mcpServer?}] (older records may carry an unused `entry` hash), read on first use, rewritten whole (temp+rename, 0600) after each bind/revoke; a missing file is an empty list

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
| [`FactoryGrants`](#interface-FactoryGrants) | type | ×3 | ×3 |  | `pi-host/src/engine/factoryGrants.ts:54-64` |
| [`ThreadGrant`](#interface-ThreadGrant) | type | ×3 | ×5 | A thread's tool grant, bound with `engineSession`, the engine's id of the thread (default `session`). A gigachad… | `pi-host/src/engine/factoryGrants.ts:52` |
| [`createFactoryGrants`](#interface-createFactoryGrants) | function | ×2 | ×2 | Factory grants over `runCli`, recording each bound grant in `statePath` (in memory without one). | `pi-host/src/engine/factoryGrants.ts:78-116` |
| [`FACTORY_GRANTS_FILE`](#interface-FACTORY_GRANTS_FILE) | constant | ×1 | ×1 | The file name of pi-host's record of the factory grants it bound, kept in the tool server's state dir. | `pi-host/src/engine/factoryGrants.ts:39` |
| [`FACTORY_SERVER`](#interface-FACTORY_SERVER) | constant | ×1 | ×4 | The server name a role lists under `serverTools` for agent-factory's tool server, and its MCP entry's name. | `pi-host/src/engine/factoryGrants.ts:36` |
| [`callFactoryCli`](#interface-callFactoryCli) | function | ×1 | ×1 | Run `factory &lt;action> '&lt;params>' --call` and answer its `result`. | `pi-host/src/engine/factoryGrants.ts:181-206` |
| [`writeAtomically`](#interface-writeAtomically) | function | ×1 | ×1 | Write `content` to `path` whole (temp file, then rename) and readable by its owner only. | `pi-host/src/engine/factoryGrants.ts:163-167` |
| [`FactoryCli`](#interface-FactoryCli) | type | ×0 | ×0 | Runs one factory action and answers its `result`; a refusal or broken CLI throws an `EngineError`. | `pi-host/src/engine/factoryGrants.ts:46` |

<a id="interface-FactoryGrants"></a>

**`FactoryGrants`** · `pi-host/src/engine/factoryGrants.ts:54-64` · type · ×3 files · ×3 uses

```ts
export type FactoryGrants
```

<a id="interface-ThreadGrant"></a>

**`ThreadGrant`** · `pi-host/src/engine/factoryGrants.ts:52` · type · ×3 files · ×5 uses

```ts
export type ThreadGrant
```

A thread's tool grant, bound with `engineSession`, the engine's id of the thread (default `session`). A gigachad
`ToolGrant` is one too: its tool server needs no engine id and ignores it.

<a id="interface-createFactoryGrants"></a>

**`createFactoryGrants`** · `pi-host/src/engine/factoryGrants.ts:78-116` · function · ×2 files · ×2 uses

```ts
export function createFactoryGrants(runCli: FactoryCli = callFactoryCli, statePath?: string): FactoryGrants
```

Factory grants over `runCli`, recording each bound grant in `statePath` (in memory without one).

<a id="interface-FACTORY_GRANTS_FILE"></a>

**`FACTORY_GRANTS_FILE`** · `pi-host/src/engine/factoryGrants.ts:39` · constant · ×1 files · ×1 uses

```ts
export const FACTORY_GRANTS_FILE
```

The file name of pi-host's record of the factory grants it bound, kept in the tool server's state dir.

<a id="interface-FACTORY_SERVER"></a>

**`FACTORY_SERVER`** · `pi-host/src/engine/factoryGrants.ts:36` · constant · ×1 files · ×4 uses

```ts
export const FACTORY_SERVER
```

The server name a role lists under `serverTools` for agent-factory's tool server, and its MCP entry's name.

<a id="interface-callFactoryCli"></a>

**`callFactoryCli`** · `pi-host/src/engine/factoryGrants.ts:181-206` · function · ×1 files · ×1 uses

```ts
export async function callFactoryCli(action: string, params: Record<string, unknown>): Promise<unknown>
```

Run `factory <action> '<params>' --call` and answer its `result`.

<a id="interface-writeAtomically"></a>

**`writeAtomically`** · `pi-host/src/engine/factoryGrants.ts:163-167` · function · ×1 files · ×1 uses

```ts
export async function writeAtomically(path: string, content: string): Promise<void>
```

Write `content` to `path` whole (temp file, then rename) and readable by its owner only.

<a id="interface-FactoryCli"></a>

**`FactoryCli`** · `pi-host/src/engine/factoryGrants.ts:46` · type · ×0 files · ×0 uses

```ts
export type FactoryCli
```

Runs one factory action and answers its `result`; a refusal or broken CLI throws an `EngineError`.
