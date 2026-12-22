# `pi-host/src/engine/index.ts`

Serves harness-bridge's Engine (the t3 engine) to the backend: one HTTP call route, an image route and an event socket.

The only gigachad code importing harness-bridge. server.ts mounts it behind the full token and the Origin check. Calls and events pass through as JSON; createSession/importNative are reshaped (role -> agent definition + tool grants of gigachad and agent-factory), model fields are replaced while a preview model pin is set, and calls that may start a thread's agent process first refresh the thread's stored setup.

Consumes:
- harness-bridge Engine (connectT3), GIGACHAD_T3_URL, token file GIGACHAD_T3_TOKEN_FILE
- roleDefinition.ts (role files)
- ToolServer via serveTools (gigachad grant issue/bind/revoke) and the tool server's token state path for the setup refresh
- threadSetup.ts and forkDefinition.ts (setup refresh; fork definitions under <stateDir>/t3/userdata/gigachad/agent-definitions)
- factoryGrants.ts (contract thread-supervisor), injectable as the `factoryGrants` option of createEngineBridge
- PREVIEW_MODEL from ../gateway/previewModel.ts (contract preview-model-pin)

Provides:
- createEngineBridge({connect, rolesDirectory, pinnedModel, factoryGrants}?): one options object, each field defaulting to the production value
- POST /engine/call {method, args[]} -> {result}; method must be in CALLABLE_METHOD_NAMES
- resyncNative(id) passes straight to Engine.resyncNative (contract engine-resync)
- GET /engine/images/{imageId}?mime=
- WS /engine/events?session=<id>|all=1[&resume=1] (contract engine-events-resume): every EngineEvent forwarded unfiltered, JSON with Sets as arrays
- websocket {open, message, close}: server.ts routes engine sockets' client frames to message
- connection: lazy Engine proxy for the tool server
- serveTools(server, setup?): grants; with {tokenStatePath, definitions?} also the setup refresh
- onSessionDeleted(listener): one listener told each session deleteSession deleted

Invariants:
- CALLABLE_METHOD_NAMES is a whitelist typed as keyof Engine; the types gate fails when the pinned harness-bridge lacks a listed one
- Event relay has no per-type whitelist
- Events socket: a `from` query parameter is refused at upgrade with 400 invalid_input; no cursor is read from the URL or logged
- Events socket with resume=1: Engine.events starts only after the first client frame {type: resume, from: non-empty string}; an invalid first frame gets an invalid_input error frame, then close
- Events socket without resume=1: Engine.events starts on open from now (cursor undefined); client frames are ignored, as is every frame after the first
- Error body {error:{code,message,capability?,field?,harness?}}; status by code (unsupported 409, conflict 409, not_found 404, unavailable 503)
- Only `send` has argument decoding (base64 image -> bytes)
- createSession and role importNative: all grants issued before the engine call, bound after it, all revoked when the engine call or a bind fails
- send, runCommand and commands (PROCESS_STARTING_METHODS), through /engine/call and through connection alike, await threadSetup.refresh first; the refresh never rejects, so the call always proceeds
- deleteSession, once it succeeded: gigachad token revoked, factory grants revoked by session when recorded, then the deletion listener runs
- With a pinned model: every createSession, every setModel naming a model and every imported thread reach the engine on the pinned model
- ENGINE_DEFINITIONS_DIRECTORY must follow run-t3-engine.sh's base dir (${XDG_STATE_HOME:-~/.local/state}/gigachad-bot/t3): one engine serves development and production

Facts:
- Engine reconnects lazily after an `unavailable` failure
- Forks and turns on threads started elsewhere are not pinned
- The cursor moved from the URL to a resume frame because long threads' cursors made the request line exceed limits (HTTP 431)

## Directory

- [`pi-host/src/engine/`](../engine.md)

## Imports

- [`pi-host/src/auth.ts`](../auth.ts.md)
- [`pi-host/src/engine/factoryGrants.ts`](factoryGrants.ts.md)
- [`pi-host/src/engine/forkDefinition.ts`](forkDefinition.ts.md)
- [`pi-host/src/engine/roleDefinition.ts`](roleDefinition.ts.md)
- [`pi-host/src/engine/threadSetup.ts`](threadSetup.ts.md)
- [`pi-host/src/gateway/previewModel.ts`](../gateway/previewModel.ts.md)
- [`pi-host/src/json.ts`](../json.ts.md)

## Imported by

- [`pi-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EVENTS_PATH`](#interface-EVENTS_PATH) | constant | ×1 | ×1 |  | `pi-host/src/engine/index.ts:94` |
| [`EngineBridge`](#interface-EngineBridge) | type | ×1 | ×1 |  | `pi-host/src/engine/index.ts:109-128` |
| [`EngineSocketData`](#interface-EngineSocketData) | type | ×1 | ×4 | The data of one `/engine/events` socket; `isAwaitingResume` holds until its resume frame arrived, `stop` ends its… | `pi-host/src/engine/index.ts:103-105` |
| [`createEngineBridge`](#interface-createEngineBridge) | function | ×1 | ×2 |  | `pi-host/src/engine/index.ts:155-407` |
| [`EngineBridgeOptions`](#interface-EngineBridgeOptions) | interface | ×0 | ×0 | A bridge over `connect`, called lazily on first use and again after the engine failed `unavailable`; roles are read… | `pi-host/src/engine/index.ts:148-153` |
| [`connectEngine`](#interface-connectEngine) | function | ×0 | ×0 | Connect to the t3 engine of the contract, reading the token file on each connect so a re-issued token is used. | `pi-host/src/engine/index.ts:131-133` |
| [`lastSessionModel`](#interface-lastSessionModel) | function | ×0 | ×0 | The last `provider/model` and thinking level a Pi session file switched to. | `pi-host/src/engine/index.ts:487-505` |

<a id="interface-EVENTS_PATH"></a>

**`EVENTS_PATH`** · `pi-host/src/engine/index.ts:94` · constant · ×1 files · ×1 uses

```ts
export const EVENTS_PATH
```

<a id="interface-EngineBridge"></a>

**`EngineBridge`** · `pi-host/src/engine/index.ts:109-128` · type · ×1 files · ×1 uses

```ts
export type EngineBridge
```

<a id="interface-EngineSocketData"></a>

**`EngineSocketData`** · `pi-host/src/engine/index.ts:103-105` · type · ×1 files · ×4 uses

```ts
export type EngineSocketData
```

The data of one `/engine/events` socket; `isAwaitingResume` holds until its resume frame arrived, `stop` ends its
engine iteration.

<a id="interface-createEngineBridge"></a>

**`createEngineBridge`** · `pi-host/src/engine/index.ts:155-407` · function · ×1 files · ×2 uses

```ts
export function createEngineBridge({
  connect = connectEngine,
  rolesDirectory = ROLES_DIRECTORY,
  pinnedModel = PREVIEW_MODEL,
  factoryGrants = createFactoryGrants(),
}: EngineBridgeOptions = {}): EngineBridge
```

<a id="interface-EngineBridgeOptions"></a>

**`EngineBridgeOptions`** · `pi-host/src/engine/index.ts:148-153` · interface · ×0 files · ×0 uses

```ts
export interface EngineBridgeOptions
```

A bridge over `connect`, called lazily on first use and again after the engine failed `unavailable`; roles are read
from `rolesDirectory`; `pinnedModel` replaces the model of every thread start and model change; `factoryGrants` holds
agent-factory's grants.

<a id="interface-connectEngine"></a>

**`connectEngine`** · `pi-host/src/engine/index.ts:131-133` · function · ×0 files · ×0 uses

```ts
export async function connectEngine(): Promise<Engine>
```

Connect to the t3 engine of the contract, reading the token file on each connect so a re-issued token is used.

<a id="interface-lastSessionModel"></a>

**`lastSessionModel`** · `pi-host/src/engine/index.ts:487-505` · function · ×0 files · ×0 uses

```ts
export async function lastSessionModel(path: string): Promise<{ model?: string; thinking?: string }>
```

The last `provider/model` and thinking level a Pi session file switched to.
