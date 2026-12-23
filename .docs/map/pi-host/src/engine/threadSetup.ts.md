# `pi-host/src/engine/threadSetup.ts`

Turn-start refresh: re-resolves a role thread's place before each turn and applies it when its config version changed.

Makes an existing thread follow committed changes of its place files, role file and backend record from its next turn on, without touching a running turn. The new definition reaches the engine only through Engine.setAgent; nothing is read back from the engine. Never rejects: a failure leaves the thread as it is and puts one notice on it. Also holds the store of each thread's last applied config version and the rule for the thinking level under the preview model pin.

Consumes:
- the backend's thread records (ThreadRecords: GET/POST /api/internal/tools/threads/{id}/config via tools/backend.ts)
- tool server's bound-token state file (token, session, role, tools): adoption role, and the gigachad grant's token and tools
- resolveThreadPlace and placeSetup (roleDefinition.ts)
- factoryGrants.ts: latestBound(session, engineSession) for the thread's factory MCP entry and tools; issue for fresh grants, bound with engineSession
- json.ts: jsonFileRecord for the version file, readIfPresent for the bound-token file
- Engine.getSession (status, harness, model, workspace, harnessSessionId), setAgent, setModel; harnesses (the pinned model's thinkingLevels)

Provides:
- createThreadSetup(options).refresh(engine, session)
- configVersionStore(statePath?): get/set/delete of a thread's config version
- ThreadRecords and ConfigVersions types
- runnableThinking(engine, pinnedModel, thinking): the level to ask for under the pin, shared with index.ts

Invariants:
- No record: adopted only with a bound gigachad token (last bound token's role, deviations {harness, model, thinking} of the session now; a 409 rereads); no record and no token = untouched
- A running thread (getSession status running) is skipped
- Same version as stored: nothing else happens (no setAgent, no setModel)
- Changed version: setAgent and setModel only when the resolved harness is the thread's; the version is stored either way, after both
- The thread's gigachad entry is rebuilt from the last bound token as `{name, url: <toolServer.url>/mcp, Authorization: Bearer <token>}`; the factory entry is the last recorded one with its entry for the thread's Pi session id (summary harnessSessionId, contract factory-pi-engine)
- A grant is re-issued (bound before setAgent, revoked if it fails) only when the place's tool set differs or the grant is unknown; old tokens stay valid
- setModel only when model or a resolved thinking, both after the pin is applied, differs from the session's
- runnableThinking: the pinned model's nearest level (the lower on a tie), undefined when it has none; unchanged without a pin, for an unlisted model or an unknown level
- A failure stores no version; refreshes of one thread run in sequence

State:
- thread-config-versions.pi.json beside tool-server.json (path from server.ts): {session: version}, read on first use, rewritten whole (0600) after each change; in memory without a path

Facts:
- Triggered for send, runCommand and commands only (PROCESS_STARTING_METHODS in index.ts)
- An equal definition is not skipped here: setAgent with an equal definition changes nothing observable (harness-bridge contract)

## Directory

- [`pi-host/src/engine/`](../engine.md)

## Imports

- [`pi-host/src/engine/factoryGrants.ts`](factoryGrants.ts.md)
- [`pi-host/src/engine/roleDefinition.ts`](roleDefinition.ts.md)
- [`pi-host/src/json.ts`](../json.ts.md)

## Imported by

- [`pi-host/src/engine/index.ts`](index.ts.md)
- [`pi-host/src/server.ts`](../server.ts.md)
- [`pi-host/src/tools/backend.ts`](../tools/backend.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadRecords`](#interface-ThreadRecords) | type | ×2 | ×2 | The backend's thread records (contract thread-config, internal routes). | `pi-host/src/engine/threadSetup.ts:45-50` |
| [`configVersionStore`](#interface-configVersionStore) | function | ×2 | ×2 | Versions kept in `statePath`, read on first use and written whole after each change; in memory without one. | `pi-host/src/engine/threadSetup.ts:234-250` |
| [`ConfigVersions`](#interface-ConfigVersions) | type | ×1 | ×1 | The config version each thread last applied. | `pi-host/src/engine/threadSetup.ts:53-57` |
| [`ThreadSetup`](#interface-ThreadSetup) | type | ×1 | ×1 |  | `pi-host/src/engine/threadSetup.ts:71-74` |
| [`createThreadSetup`](#interface-createThreadSetup) | function | ×1 | ×1 |  | `pi-host/src/engine/threadSetup.ts:87-114` |
| [`runnableThinking`](#interface-runnableThinking) | function | ×1 | ×1 | The thinking level to ask of the engine in place of `thinking` while `pinnedModel` is set. | `pi-host/src/engine/threadSetup.ts:217-231` |
| [`ThreadSetupOptions`](#interface-ThreadSetupOptions) | type | ×0 | ×0 |  | `pi-host/src/engine/threadSetup.ts:59-69` |

<a id="interface-ThreadRecords"></a>

**`ThreadRecords`** · `pi-host/src/engine/threadSetup.ts:45-50` · type · ×2 files · ×2 uses

```ts
export type ThreadRecords
```

The backend's thread records (contract thread-config, internal routes).

<a id="interface-configVersionStore"></a>

**`configVersionStore`** · `pi-host/src/engine/threadSetup.ts:234-250` · function · ×2 files · ×2 uses

```ts
export function configVersionStore(statePath?: string): ConfigVersions
```

Versions kept in `statePath`, read on first use and written whole after each change; in memory without one.

<a id="interface-ConfigVersions"></a>

**`ConfigVersions`** · `pi-host/src/engine/threadSetup.ts:53-57` · type · ×1 files · ×1 uses

```ts
export type ConfigVersions
```

The config version each thread last applied.

<a id="interface-ThreadSetup"></a>

**`ThreadSetup`** · `pi-host/src/engine/threadSetup.ts:71-74` · type · ×1 files · ×1 uses

```ts
export type ThreadSetup
```

<a id="interface-createThreadSetup"></a>

**`createThreadSetup`** · `pi-host/src/engine/threadSetup.ts:87-114` · function · ×1 files · ×1 uses

```ts
export function createThreadSetup(options: ThreadSetupOptions): ThreadSetup
```

<a id="interface-runnableThinking"></a>

**`runnableThinking`** · `pi-host/src/engine/threadSetup.ts:217-231` · function · ×1 files · ×1 uses

```ts
export async function runnableThinking(
  engine: Engine,
  pinnedModel: string | undefined,
  thinking: ThinkingLevel | undefined,
): Promise<ThinkingLevel | undefined>
```

The thinking level to ask of the engine in place of `thinking` while `pinnedModel` is set.

- A level the pinned model lacks becomes its nearest one, the lower of two equally near; undefined when it has none
- Without a pin, or for a model or level the engine does not know, `thinking` stays: the engine judges it

<a id="interface-ThreadSetupOptions"></a>

**`ThreadSetupOptions`** · `pi-host/src/engine/threadSetup.ts:59-69` · type · ×0 files · ×0 uses

```ts
export type ThreadSetupOptions
```
