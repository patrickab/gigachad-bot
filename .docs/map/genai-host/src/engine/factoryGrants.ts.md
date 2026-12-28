# `genai-host/src/engine/factoryGrants.ts`

Gives agent threads access to the agent factory's tools and takes it back when the thread is deleted.

Some agent roles may start and steer factory work through the factory's own tool server. A thread needs a grant for that: a token tied to the thread and to a list of tools. This file obtains grants through the factory's command line and remembers them, so a refreshed thread can keep the one it has.

Consumes:
- The factory's grants.issue, grants.bind and grants.revoke actions, run through `factoryCli.ts`

Provides:
- Grants that are issued first, then bound to a thread or revoked
- The last grant bound to a thread with its connection entry
- Revocation of a deleted thread's grants, tried again at later deletions when it failed
- The default grants runner, which turns a failed factory action into an engine error

Invariants:
- `factory-grants.json` is the only place a bound MCP entry and its token live, because the CLI cannot report a grant's tools; it lies in the tool state directory beside `tool-server.json`, one per genai-host
- The token must never reach a log or error message
- A moved thread (Pi session id differs from thread id) binds with `engineSession`; a grant of such a thread recorded without it does not count as its latest
- Deleting a thread without a recorded grant never runs the factory command
- A deleted thread's grants stay recorded, marked as deleted, until the factory revoked them by session, even after a revocation by id

State:
- The bound grants, in the state file it is given, else in memory

Facts:
- A restarted factory tool server or an older factory release keeps a bound token after a revocation by grant id, so a deleted thread is revoked by session
- A failed revocation is only logged; it is tried again only when another thread with a recorded grant is deleted
- A deletion revokes its own thread first and stops at the first failure, so a hanging CLI holds it for one timeout only
- A refusal with code `invalid` is the caller's fault, every other failure counts as unavailable
- A recorded grant without an entry is replaced at the thread's next config change, while the old one stays valid

## Directory

- [`genai-host/src/engine/`](../engine.md)

## Imports

- [`genai-host/src/factoryCli.ts`](../factoryCli.ts.md)
- [`genai-host/src/json.ts`](../json.ts.md)

## Imported by

- [`genai-host/src/engine/index.ts`](index.ts.md)
- [`genai-host/src/engine/roleDefinition.ts`](roleDefinition.ts.md)
- [`genai-host/src/engine/threadSetup.ts`](threadSetup.ts.md)
- [`genai-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryGrants`](#interface-FactoryGrants) | type | ×3 | ×3 |  | `genai-host/src/engine/factoryGrants.ts:20-30` |
| [`ThreadGrant`](#interface-ThreadGrant) | type | ×3 | ×5 | A thread's tool grant; `engineSession` is the engine's id of the thread where it differs from `session`. | `genai-host/src/engine/factoryGrants.ts:18` |
| [`createFactoryGrants`](#interface-createFactoryGrants) | function | ×2 | ×2 | Without `statePath` the bound grants are forgotten on restart. | `genai-host/src/engine/factoryGrants.ts:43-89` |
| [`FACTORY_GRANTS_FILE`](#interface-FACTORY_GRANTS_FILE) | constant | ×1 | ×1 |  | `genai-host/src/engine/factoryGrants.ts:12` |
| [`FACTORY_SERVER`](#interface-FACTORY_SERVER) | constant | ×1 | ×4 |  | `genai-host/src/engine/factoryGrants.ts:10` |
| [`callFactoryCli`](#interface-callFactoryCli) | function | ×1 | ×1 |  | `genai-host/src/engine/factoryGrants.ts:124-132` |
| [`FactoryCli`](#interface-FactoryCli) | type | ×0 | ×0 | Answers the action's `result`; a refusal or broken CLI rejects with an `EngineError`. | `genai-host/src/engine/factoryGrants.ts:15` |

<a id="interface-FactoryGrants"></a>

**`FactoryGrants`** · `genai-host/src/engine/factoryGrants.ts:20-30` · type · ×3 files · ×3 uses

```ts
export type FactoryGrants
```

<a id="interface-ThreadGrant"></a>

**`ThreadGrant`** · `genai-host/src/engine/factoryGrants.ts:18` · type · ×3 files · ×5 uses

```ts
export type ThreadGrant
```

A thread's tool grant; `engineSession` is the engine's id of the thread where it differs from `session`.

<a id="interface-createFactoryGrants"></a>

**`createFactoryGrants`** · `genai-host/src/engine/factoryGrants.ts:43-89` · function · ×2 files · ×2 uses

```ts
export function createFactoryGrants(runCli: FactoryCli = callFactoryCli, statePath?: string): FactoryGrants
```

Without `statePath` the bound grants are forgotten on restart.

<a id="interface-FACTORY_GRANTS_FILE"></a>

**`FACTORY_GRANTS_FILE`** · `genai-host/src/engine/factoryGrants.ts:12` · constant · ×1 files · ×1 uses

```ts
export const FACTORY_GRANTS_FILE
```

<a id="interface-FACTORY_SERVER"></a>

**`FACTORY_SERVER`** · `genai-host/src/engine/factoryGrants.ts:10` · constant · ×1 files · ×4 uses

```ts
export const FACTORY_SERVER
```

<a id="interface-callFactoryCli"></a>

**`callFactoryCli`** · `genai-host/src/engine/factoryGrants.ts:124-132` · function · ×1 files · ×1 uses

```ts
export async function callFactoryCli(action: string, params: Record<string, unknown>): Promise<unknown>
```

<a id="interface-FactoryCli"></a>

**`FactoryCli`** · `genai-host/src/engine/factoryGrants.ts:15` · type · ×0 files · ×0 uses

```ts
export type FactoryCli
```

Answers the action's `result`; a refusal or broken CLI rejects with an `EngineError`.
