# `pi-host/src/engine/index.ts`

Serves harness-bridge's Engine (by default the Pi engine with moved and frozen threads) over HTTP and an event socket.

server.ts mounts it behind the full token and the Origin check. Calls and events pass through as JSON; createSession with a role starts on the thread's resolved place (role file, global and project place files, deviations) plus tool grants, model fields are replaced while a preview model pin is set, and calls that may start a thread's agent process first run the turn-start refresh, except on a frozen thread. In a preview with the own-threads switch set, only threads this pi-host created can be changed.

Consumes:
- Default connect: harness-bridge/pi connectPi (its defaults) wrapped in PiThreadsEngine over openThreadsStore() (contract pi-only-engine); a new PiThreadsEngine per connect, so a reconnect reads the store again
- roleDefinition.ts: resolveThreadPlace, parseDeviations, placeSetup, grantedAgent (contract thread-config)
- ToolServer via serveTools (gigachad grant issue/bind/revoke), the tool server's token state path and the backend's thread records for the refresh
- threadSetup.ts (turn-start refresh, config version store, runnableThinking: the thinking level under the pin)
- factoryGrants.ts (contract thread-supervisor), injectable as the `factoryGrants` option
- PREVIEW_MODEL from ../gateway/previewModel.ts (contract preview-model-pin)
- ownThreads.ts guard over the file GIGACHAD_OWN_THREADS_FILE names (contract own-threads); unset or empty: no guard

Provides:
- createEngineBridge({connect, rolesDirectory, globalPlaceFile, pinnedModel, factoryGrants, configVersions, ownThreadsFile}?): each field defaults to the production value; globalPlaceFile undefined = harness-bridge's ~/.config/agents/place.md, null = none
- POST /engine/call {method, args[]} -> {result}; method must be in CALLABLE_METHOD_NAMES
- POST /engine/resolve {workspace, role, deviations?} -> {harness, model, thinking|null, worktree, serverTools, provenance, layers, version}; read-only
- GET /engine/images/{imageId}?mime=
- WS /engine/events?session=<id>|all=1[&resume=1] (contract engine-events-resume)
- websocket {open, message, close}: server.ts routes engine sockets' client frames to message
- connection: lazy Engine proxy for the tool server; serves the callable methods plus image, setAgent and injectContext
- serveTools(server, setup?): grants; with {tokenStatePath, records} also the turn-start refresh
- onSessionDeleted(listener): one listener told each session deleteSession deleted

Invariants:
- No connection to the retired engine and no GIGACHAD_ENGINE variable
- CALLABLE_METHOD_NAMES and CONNECTION_ONLY_METHOD_NAMES are whitelists typed as keyof Engine; the types gate fails when the pinned harness-bridge lacks a listed one; an unlisted method is invalid_input
- /engine/call never serves image, setAgent or injectContext: only pi-host's own code reaches them through connection
- A definition reaches the engine only through createSession and setAgent: pi-host reads none back and writes no engine-private file
- createSession with a role refuses top-level harness, model or thinking (invalid_input): they come from the resolved place; role null keeps the explicit form and needs a harness
- createSession with a role stores the place's config version for the new thread (a store failure is only logged); deleteSession forgets it
- createSession: all grants issued before the engine call, bound after it with the new summary's id and its harnessSessionId as engineSession (contract factory-pi-engine; only the factory grant uses it), all revoked when the engine call or a bind fails
- send, runCommand and commands, through /engine/call and through connection alike, await threadSetup.refresh first; the refresh never rejects; a frozen thread (PiThreadsEngine.isFrozen) is not refreshed, so no grant is issued for a thread that is refused as read-only anyway
- A PlaceError or RoleError answers 400 invalid_input naming the file and its issues
- The resolve answer's worktree is the resolved place's (contract places-worktree); the bridge never opens a workspace or changes a thread's cwd, the backend does
- deleteSession, once it succeeded: gigachad token revoked, factory grants revoked by session when recorded, config version forgotten, then the deletion listener runs
- With a pinned model: every createSession, every setModel naming a model or a thinking level and every model the refresh applies are on the pinned model
- Events socket: a `from` query parameter is refused at upgrade; with resume=1 events start only after the first {type: resume, from} frame
- Error body {error:{code,message,capability?,field?,harness?}}; status by code (unsupported 409, conflict 409, not_found 404, unavailable 503)
- Every method of /engine/call and connection goes through reachEngine: the own-threads guard decides before the refresh and the engine; the events and image routes, reads only, bypass it, and so does the pin's own harnesses() read
- With a pinned model: a thinking level it lacks becomes its nearest one at createSession and setModel

Facts:
- Engine reconnects lazily after an `unavailable` failure
- The cursor moved from the URL to a resume frame because long threads' cursors made the request line exceed limits (HTTP 431)
- On Pi a new thread's id equals its Pi session id, so creation binds without engineSession in practice
- The model pin applies to /engine/call only: connection passes createSession and setModel as given

## Directory

- [`pi-host/src/engine/`](../engine.md)

## Imports

- [`pi-host/src/engine/factoryGrants.ts`](factoryGrants.ts.md)
- [`pi-host/src/engine/ownThreads.ts`](ownThreads.ts.md)
- [`pi-host/src/engine/piThreads.ts`](piThreads.ts.md)
- [`pi-host/src/engine/roleDefinition.ts`](roleDefinition.ts.md)
- [`pi-host/src/engine/threadSetup.ts`](threadSetup.ts.md)
- [`pi-host/src/engine/threadsStore.ts`](threadsStore.ts.md)
- [`pi-host/src/gateway/previewModel.ts`](../gateway/previewModel.ts.md)
- [`pi-host/src/json.ts`](../json.ts.md)

## Imported by

- [`pi-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EVENTS_PATH`](#interface-EVENTS_PATH) | constant | ×1 | ×1 |  | `pi-host/src/engine/index.ts:114` |
| [`EngineBridge`](#interface-EngineBridge) | type | ×1 | ×1 |  | `pi-host/src/engine/index.ts:129-148` |
| [`EngineSocketData`](#interface-EngineSocketData) | type | ×1 | ×4 | The data of one `/engine/events` socket; `isAwaitingResume` holds until its resume frame arrived, `stop` ends its… | `pi-host/src/engine/index.ts:123-125` |
| [`createEngineBridge`](#interface-createEngineBridge) | function | ×1 | ×2 |  | `pi-host/src/engine/index.ts:174-460` |
| [`EngineBridgeOptions`](#interface-EngineBridgeOptions) | interface | ×0 | ×0 | A bridge over `connect`, called lazily on first use and again after the engine failed `unavailable`; roles are read… | `pi-host/src/engine/index.ts:163-172` |

<a id="interface-EVENTS_PATH"></a>

**`EVENTS_PATH`** · `pi-host/src/engine/index.ts:114` · constant · ×1 files · ×1 uses

```ts
export const EVENTS_PATH
```

<a id="interface-EngineBridge"></a>

**`EngineBridge`** · `pi-host/src/engine/index.ts:129-148` · type · ×1 files · ×1 uses

```ts
export type EngineBridge
```

<a id="interface-EngineSocketData"></a>

**`EngineSocketData`** · `pi-host/src/engine/index.ts:123-125` · type · ×1 files · ×4 uses

```ts
export type EngineSocketData
```

The data of one `/engine/events` socket; `isAwaitingResume` holds until its resume frame arrived, `stop` ends its
engine iteration.

<a id="interface-createEngineBridge"></a>

**`createEngineBridge`** · `pi-host/src/engine/index.ts:174-460` · function · ×1 files · ×2 uses

```ts
export function createEngineBridge({
  connect = connectPiThreads,
  rolesDirectory = ROLES_DIRECTORY,
  globalPlaceFile,
  pinnedModel = PREVIEW_MODEL,
  factoryGrants = createFactoryGrants(),
  configVersions = configVersionStore(),
  ownThreadsFile = process.env.GIGACHAD_OWN_THREADS_FILE,
  skillLibrary,
}: EngineBridgeOptions = {}): EngineBridge
```

<a id="interface-EngineBridgeOptions"></a>

**`EngineBridgeOptions`** · `pi-host/src/engine/index.ts:163-172` · interface · ×0 files · ×0 uses

```ts
export interface EngineBridgeOptions
```

A bridge over `connect`, called lazily on first use and again after the engine failed `unavailable`; roles are read
from `rolesDirectory`; `globalPlaceFile` is the global place file (undefined: harness-bridge's default, null: none);
`pinnedModel` replaces the model of every thread start and model change, with a thinking level it has;
`factoryGrants` holds agent-factory's grants; `configVersions` each thread's last applied config version
(default: in memory); `ownThreadsFile` lists the only threads that may be changed (unset or empty: every thread may);
`skillLibrary` is the folder of the user's skills (default: harness-bridge's).
