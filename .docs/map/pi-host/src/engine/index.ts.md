# `pi-host/src/engine/index.ts`

Serves harness-bridge's Engine (the t3 engine) to the backend: call, resolve and image routes and an event socket.

The only gigachad code importing harness-bridge; server.ts mounts it behind the full token and the Origin check. Calls and events pass through as JSON; createSession/importNative with a role start on the thread's resolved place (role file, global and project place files, deviations) plus tool grants, model fields are replaced while a preview model pin is set, and calls that may start a thread's agent process first run the turn-start refresh.

Consumes:
- harness-bridge Engine (connectT3), GIGACHAD_T3_URL, token file GIGACHAD_T3_TOKEN_FILE
- roleDefinition.ts: resolveThreadPlace, parseDeviations, placeSetup, grantedAgent (contract thread-config)
- ToolServer via serveTools (gigachad grant issue/bind/revoke), the tool server's token state path and the backend's thread records for the refresh
- threadSetup.ts (turn-start refresh, config version store)
- factoryGrants.ts (contract thread-supervisor), injectable as the `factoryGrants` option
- PREVIEW_MODEL from ../gateway/previewModel.ts (contract preview-model-pin)

Provides:
- createEngineBridge({connect, rolesDirectory, globalPlaceFile, pinnedModel, factoryGrants, configVersions}?): each field defaults to the production value; globalPlaceFile undefined = harness-bridge's ~/.config/agents/place.md, null = none
- POST /engine/call {method, args[]} -> {result}; method must be in CALLABLE_METHOD_NAMES
- POST /engine/resolve {workspace, role, deviations?} -> {harness, model, thinking|null, worktree, serverTools, provenance, layers, version}; read-only
- GET /engine/images/{imageId}?mime=
- WS /engine/events?session=<id>|all=1[&resume=1] (contract engine-events-resume)
- websocket {open, message, close}: server.ts routes engine sockets' client frames to message
- connection: lazy Engine proxy for the tool server; serves the callable methods plus image, setAgent and injectContext (contract engine-choice)
- serveTools(server, setup?): grants; with {tokenStatePath, records} also the turn-start refresh
- onSessionDeleted(listener): one listener told each session deleteSession deleted

Invariants:
- CALLABLE_METHOD_NAMES and CONNECTION_ONLY_METHOD_NAMES are whitelists typed as keyof Engine; the types gate fails when the pinned harness-bridge lacks a listed one
- /engine/call never serves image, setAgent or injectContext: only pi-host's own code reaches them through connection
- A definition reaches the engine only through createSession, importNative and setAgent (contract engine-choice, Thread setups): pi-host reads none back and writes no engine-private file
- createSession with a role refuses top-level harness, model or thinking (invalid_input): they come from the resolved place; role null keeps the explicit form and needs a harness
- importNative with a role needs a harness string and resolves with it as a deviation (as the backend records it), so the place's default harness never fails an import; the import keeps its own model (withSessionModel)
- createSession and role importNative store the place's config version for the new thread (a store failure is only logged); deleteSession forgets it
- createSession and role importNative: all grants issued before the engine call, bound after it, all revoked when the engine call or a bind fails
- send, runCommand and commands, through /engine/call and through connection alike, await threadSetup.refresh first; the refresh never rejects
- A PlaceError or RoleError answers 400 invalid_input naming the file and its issues
- The resolve answer's worktree is the resolved place's (contract places-worktree); the bridge never opens a workspace or changes a thread's cwd, the backend does
- deleteSession, once it succeeded: gigachad token revoked, factory grants revoked by session when recorded, config version forgotten, then the deletion listener runs
- With a pinned model: every createSession, every setModel naming a model, every imported thread and every model the refresh applies are on the pinned model
- Events socket: a `from` query parameter is refused at upgrade; with resume=1 events start only after the first {type: resume, from} frame
- Error body {error:{code,message,capability?,field?,harness?}}; status by code (unsupported 409, conflict 409, not_found 404, unavailable 503)

Facts:
- Engine reconnects lazily after an `unavailable` failure
- The cursor moved from the URL to a resume frame because long threads' cursors made the request line exceed limits (HTTP 431)

## Directory

- [`pi-host/src/engine/`](../engine.md)

## Imports

- [`pi-host/src/auth.ts`](../auth.ts.md)
- [`pi-host/src/engine/factoryGrants.ts`](factoryGrants.ts.md)
- [`pi-host/src/engine/roleDefinition.ts`](roleDefinition.ts.md)
- [`pi-host/src/engine/threadSetup.ts`](threadSetup.ts.md)
- [`pi-host/src/gateway/previewModel.ts`](../gateway/previewModel.ts.md)
- [`pi-host/src/json.ts`](../json.ts.md)

## Imported by

- [`pi-host/src/engine/engineChoice.ts`](engineChoice.ts.md)
- [`pi-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EVENTS_PATH`](#interface-EVENTS_PATH) | constant | ×1 | ×1 |  | `pi-host/src/engine/index.ts:111` |
| [`EngineBridge`](#interface-EngineBridge) | type | ×1 | ×1 |  | `pi-host/src/engine/index.ts:126-145` |
| [`EngineSocketData`](#interface-EngineSocketData) | type | ×1 | ×4 | The data of one `/engine/events` socket; `isAwaitingResume` holds until its resume frame arrived, `stop` ends its… | `pi-host/src/engine/index.ts:120-122` |
| [`connectEngine`](#interface-connectEngine) | function | ×1 | ×1 | Connect to the t3 engine of the contract, reading the token file on each connect so a re-issued token is used. | `pi-host/src/engine/index.ts:148-150` |
| [`createEngineBridge`](#interface-createEngineBridge) | function | ×1 | ×2 |  | `pi-host/src/engine/index.ts:175-492` |
| [`EngineBridgeOptions`](#interface-EngineBridgeOptions) | interface | ×0 | ×0 | A bridge over `connect`, called lazily on first use and again after the engine failed `unavailable`; roles are read… | `pi-host/src/engine/index.ts:166-173` |
| [`lastSessionModel`](#interface-lastSessionModel) | function | ×0 | ×0 | The last `provider/model` and thinking level a Pi session file switched to. | `pi-host/src/engine/index.ts:564-582` |

<a id="interface-EVENTS_PATH"></a>

**`EVENTS_PATH`** · `pi-host/src/engine/index.ts:111` · constant · ×1 files · ×1 uses

```ts
export const EVENTS_PATH
```

<a id="interface-EngineBridge"></a>

**`EngineBridge`** · `pi-host/src/engine/index.ts:126-145` · type · ×1 files · ×1 uses

```ts
export type EngineBridge
```

<a id="interface-EngineSocketData"></a>

**`EngineSocketData`** · `pi-host/src/engine/index.ts:120-122` · type · ×1 files · ×4 uses

```ts
export type EngineSocketData
```

The data of one `/engine/events` socket; `isAwaitingResume` holds until its resume frame arrived, `stop` ends its
engine iteration.

<a id="interface-connectEngine"></a>

**`connectEngine`** · `pi-host/src/engine/index.ts:148-150` · function · ×1 files · ×1 uses

```ts
export async function connectEngine(): Promise<Engine>
```

Connect to the t3 engine of the contract, reading the token file on each connect so a re-issued token is used.

<a id="interface-createEngineBridge"></a>

**`createEngineBridge`** · `pi-host/src/engine/index.ts:175-492` · function · ×1 files · ×2 uses

```ts
export function createEngineBridge({
  connect = connectEngine,
  rolesDirectory = ROLES_DIRECTORY,
  globalPlaceFile,
  pinnedModel = PREVIEW_MODEL,
  factoryGrants = createFactoryGrants(),
  configVersions = configVersionStore(),
}: EngineBridgeOptions = {}): EngineBridge
```

<a id="interface-EngineBridgeOptions"></a>

**`EngineBridgeOptions`** · `pi-host/src/engine/index.ts:166-173` · interface · ×0 files · ×0 uses

```ts
export interface EngineBridgeOptions
```

A bridge over `connect`, called lazily on first use and again after the engine failed `unavailable`; roles are read
from `rolesDirectory`; `globalPlaceFile` is the global place file (undefined: harness-bridge's default, null: none);
`pinnedModel` replaces the model of every thread start and model change; `factoryGrants` holds agent-factory's
grants; `configVersions` each thread's last applied config version (default: in memory).

<a id="interface-lastSessionModel"></a>

**`lastSessionModel`** · `pi-host/src/engine/index.ts:564-582` · function · ×0 files · ×0 uses

```ts
export async function lastSessionModel(path: string): Promise<{ model?: string; thinking?: string }>
```

The last `provider/model` and thinking level a Pi session file switched to.
