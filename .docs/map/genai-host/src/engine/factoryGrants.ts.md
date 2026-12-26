# `genai-host/src/engine/factoryGrants.ts`

Gives agent threads access to the agent factory's tools and takes it back when the thread is deleted.

Some agent roles may start and steer factory work through the factory's own tool server. A thread needs a grant for that: a token tied to the thread and to a list of tools. This file obtains grants through the factory's command line and remembers them, so a thread whose setup is refreshed can keep the one it has.

Consumes:
- The factory's grants.issue, grants.bind and grants.revoke actions, run through the shared command line runner `factoryCli.ts`

Provides:
- Grants that are issued first, then bound to a thread or revoked
- The last grant bound to a thread with its connection entry, for the setup refresh
- Revocation of a deleted thread's grants, tried again at later deletions when it failed
- The default grants runner, which turns a failed factory action into an engine error whose message names the action and the factory's code

Invariants:
- genai-host can read an entry, token included, only from this record: neither the factory command nor the engine gives it back
- A token never appears in a log or an error message; a malformed answer is reported by its field names only
- A thread whose engine session id differs from its own id (a moved thread) is bound and looked up with both ids
- Deleting a thread without a recorded grant never runs the factory command
- A deleted thread's grants stay recorded, marked as deleted, until the factory revoked them: dropping them earlier would leave a valid token nobody revokes

State:
- The bound grants, in the state file it is given, else in memory and lost on restart

Facts:
- A failed revocation is only logged, the thread's deletion stands; it is tried again only when another thread with a recorded grant is deleted, so until then the token stays valid at the factory
- A deletion revokes its own thread first and stops at the first failure, so a hanging factory command holds it for one timeout only
- Revoking a single grant by its id does not drop the record of a deleted thread's grant: the factory drops only unbound grants by id
- A refusal with code `invalid` is the caller's fault, every other failure counts as the factory being unavailable
- A recorded grant without an entry gets replaced at the thread's next config change, while the old one stays valid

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
| [`FactoryGrants`](#interface-FactoryGrants) | type | ×3 | ×3 |  | `genai-host/src/engine/factoryGrants.ts:49-62` |
| [`ThreadGrant`](#interface-ThreadGrant) | type | ×3 | ×5 | A thread's tool grant, bound with `engineSession`, the engine's id of the thread (default `session`). A gigachad… | `genai-host/src/engine/factoryGrants.ts:47` |
| [`createFactoryGrants`](#interface-createFactoryGrants) | function | ×2 | ×2 | Factory grants over `runCli`, recording each bound grant in `statePath` (in memory without one). | `genai-host/src/engine/factoryGrants.ts:79-125` |
| [`FACTORY_GRANTS_FILE`](#interface-FACTORY_GRANTS_FILE) | constant | ×1 | ×1 | The file name of genai-host's record of the factory grants it bound, kept in the tool server's state dir. | `genai-host/src/engine/factoryGrants.ts:38` |
| [`FACTORY_SERVER`](#interface-FACTORY_SERVER) | constant | ×1 | ×4 | The server name a role lists under `serverTools` for agent-factory's tool server, and its MCP entry's name. | `genai-host/src/engine/factoryGrants.ts:35` |
| [`callFactoryCli`](#interface-callFactoryCli) | function | ×1 | ×1 | Run a factory action and answer its `result`; a failure is an `EngineError`. | `genai-host/src/engine/factoryGrants.ts:163-171` |
| [`FactoryCli`](#interface-FactoryCli) | type | ×0 | ×0 | Runs one factory action and answers its `result`; a refusal or broken CLI throws an `EngineError`. | `genai-host/src/engine/factoryGrants.ts:41` |

<a id="interface-FactoryGrants"></a>

**`FactoryGrants`** · `genai-host/src/engine/factoryGrants.ts:49-62` · type · ×3 files · ×3 uses

```ts
export type FactoryGrants
```

<a id="interface-ThreadGrant"></a>

**`ThreadGrant`** · `genai-host/src/engine/factoryGrants.ts:47` · type · ×3 files · ×5 uses

```ts
export type ThreadGrant
```

A thread's tool grant, bound with `engineSession`, the engine's id of the thread (default `session`). A gigachad
`ToolGrant` is one too: its tool server needs no engine id and ignores it.

<a id="interface-createFactoryGrants"></a>

**`createFactoryGrants`** · `genai-host/src/engine/factoryGrants.ts:79-125` · function · ×2 files · ×2 uses

```ts
export function createFactoryGrants(runCli: FactoryCli = callFactoryCli, statePath?: string): FactoryGrants
```

Factory grants over `runCli`, recording each bound grant in `statePath` (in memory without one).

<a id="interface-FACTORY_GRANTS_FILE"></a>

**`FACTORY_GRANTS_FILE`** · `genai-host/src/engine/factoryGrants.ts:38` · constant · ×1 files · ×1 uses

```ts
export const FACTORY_GRANTS_FILE
```

The file name of genai-host's record of the factory grants it bound, kept in the tool server's state dir.

<a id="interface-FACTORY_SERVER"></a>

**`FACTORY_SERVER`** · `genai-host/src/engine/factoryGrants.ts:35` · constant · ×1 files · ×4 uses

```ts
export const FACTORY_SERVER
```

The server name a role lists under `serverTools` for agent-factory's tool server, and its MCP entry's name.

<a id="interface-callFactoryCli"></a>

**`callFactoryCli`** · `genai-host/src/engine/factoryGrants.ts:163-171` · function · ×1 files · ×1 uses

```ts
export async function callFactoryCli(action: string, params: Record<string, unknown>): Promise<unknown>
```

Run a factory action and answer its `result`; a failure is an `EngineError`.

<a id="interface-FactoryCli"></a>

**`FactoryCli`** · `genai-host/src/engine/factoryGrants.ts:41` · type · ×0 files · ×0 uses

```ts
export type FactoryCli
```

Runs one factory action and answers its `result`; a refusal or broken CLI throws an `EngineError`.
