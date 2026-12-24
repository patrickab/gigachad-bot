# `genai-host/src/engine/index.ts`

Serves the agent engine to the backend over HTTP and websocket: threads, turns, live events, images and skills.

The backend never talks to the agent engine directly; it calls this bridge. Beyond passing calls through, it turns a role name into the full setup of a new thread (model, tools, instructions), hands out the thread's tool access, and lets a thread's setup be refreshed before a turn starts.

Consumes:
- harness-bridge's Pi engine, extended with the stored moved and frozen threads
- The engine service started by the keeper process (`piService.ts`): this bridge only uses a running one
- The place resolver, which combines role, project and user settings into a thread's setup
- The gigachad tool server and the factory grants, for a thread's tool access
- GIGACHAD_PREVIEW_MODEL and GIGACHAD_OWN_THREADS_FILE, set for preview copies of the app

Provides:
- Engine calls, setup resolution, skill lookup and images over HTTP, live events over a websocket
- The same guarded and refreshed connection for genai-host's own tool server, so there is no second one
- A notice to one listener for each deleted thread
- One log line per engine call over five seconds, from HTTP or the connection, with its method and outcome; the same threshold serves the server's slow-request log

Invariants:
- It never starts or replaces the engine service: one in genai-host's cgroup would end with genai-host's next restart, and every running turn with it
- The wait for the keeper stays below the backend's 10 s request timeout and above the keeper's connect interval
- A new engine method reaches the backend only when it is added to the callable list; setting a thread's definition is never open to HTTP
- A method that may start a thread's agent process must be on the process-starting list too, or it runs with an outdated setup
- A thread started with a role takes harness, model and thinking from the resolved setup; naming them at top level is refused
- Every call from outside or from the tool server passes the own-threads guard before the refresh and the engine
- Tool grants are issued before the thread is created and revoked when creating or binding fails
- The event cursor travels in the first websocket frame, never in the URL
- The slow-call log never holds arguments: they carry user text

State:
- The lazy engine connection, dropped after an `unavailable` error so the next use reconnects

Facts:
- awaitTurn is never logged as slow: it waits for a turn to end by design
- Without GIGACHAD_OWN_THREADS_FILE there is no own-threads guard: every thread of the shared engine may be changed
- Images leave as bytes under their id, but the images of a sent message arrive as base64
- When binding a grant fails, the grants are revoked and the call fails, but the thread already created stays in the engine
- Calls that may start an agent process, listing commands included, first wait for the setup refresh; frozen threads skip it
- With a preview model set, every thread start and model change uses that model, whatever was asked
- With `resume=1` no event is sent until the client's first frame; without it events start from now
- An engine without a listed method fails as a broken install, never as an unsupported feature
- A wrong engine token answers 502, since that is genai-host's fault and not the caller's

## Directory

- [`genai-host/src/engine/`](../engine.md)

## Imports

- [`genai-host/src/engine/factoryGrants.ts`](factoryGrants.ts.md)
- [`genai-host/src/engine/ownThreads.ts`](ownThreads.ts.md)
- [`genai-host/src/engine/piThreads.ts`](piThreads.ts.md)
- [`genai-host/src/engine/roleDefinition.ts`](roleDefinition.ts.md)
- [`genai-host/src/engine/threadSetup.ts`](threadSetup.ts.md)
- [`genai-host/src/engine/threadsStore.ts`](threadsStore.ts.md)
- [`genai-host/src/gateway/previewModel.ts`](../gateway/previewModel.ts.md)
- [`genai-host/src/json.ts`](../json.ts.md)

## Imported by

- [`genai-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EVENTS_PATH`](#interface-EVENTS_PATH) | constant | ×1 | ×1 |  | `genai-host/src/engine/index.ts:114` |
| [`EngineBridge`](#interface-EngineBridge) | type | ×1 | ×1 |  | `genai-host/src/engine/index.ts:129-148` |
| [`EngineSocketData`](#interface-EngineSocketData) | type | ×1 | ×4 | The data of one `/engine/events` socket; `isAwaitingResume` holds until its resume frame arrived, `stop` ends its… | `genai-host/src/engine/index.ts:123-125` |
| [`createEngineBridge`](#interface-createEngineBridge) | function | ×1 | ×2 |  | `genai-host/src/engine/index.ts:174-460` |
| [`EngineBridgeOptions`](#interface-EngineBridgeOptions) | interface | ×0 | ×0 | A bridge over `connect`, called lazily on first use and again after the engine failed `unavailable`; roles are read… | `genai-host/src/engine/index.ts:163-172` |

<a id="interface-EVENTS_PATH"></a>

**`EVENTS_PATH`** · `genai-host/src/engine/index.ts:114` · constant · ×1 files · ×1 uses

```ts
export const EVENTS_PATH
```

<a id="interface-EngineBridge"></a>

**`EngineBridge`** · `genai-host/src/engine/index.ts:129-148` · type · ×1 files · ×1 uses

```ts
export type EngineBridge
```

<a id="interface-EngineSocketData"></a>

**`EngineSocketData`** · `genai-host/src/engine/index.ts:123-125` · type · ×1 files · ×4 uses

```ts
export type EngineSocketData
```

The data of one `/engine/events` socket; `isAwaitingResume` holds until its resume frame arrived, `stop` ends its
engine iteration.

<a id="interface-createEngineBridge"></a>

**`createEngineBridge`** · `genai-host/src/engine/index.ts:174-460` · function · ×1 files · ×2 uses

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

**`EngineBridgeOptions`** · `genai-host/src/engine/index.ts:163-172` · interface · ×0 files · ×0 uses

```ts
export interface EngineBridgeOptions
```

A bridge over `connect`, called lazily on first use and again after the engine failed `unavailable`; roles are read
from `rolesDirectory`; `globalPlaceFile` is the global place file (undefined: harness-bridge's default, null: none);
`pinnedModel` replaces the model of every thread start and model change, with a thinking level it has;
`factoryGrants` holds agent-factory's grants; `configVersions` each thread's last applied config version
(default: in memory); `ownThreadsFile` lists the only threads that may be changed (unset or empty: every thread may);
`skillLibrary` is the folder of the user's skills (default: harness-bridge's).
