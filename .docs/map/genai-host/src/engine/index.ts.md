# `genai-host/src/engine/index.ts`

Serves the agent engine to the backend over HTTP and websocket: threads, turns, live events, agents, images and skills.

The backend never talks to the agent engine directly; it calls this bridge. Beyond passing calls through, it turns a role name and an optional agent into the full setup of a new thread (model, tools, instructions), hands out the thread's tool access, and lets a thread's setup be refreshed before a turn starts.

Consumes:
- harness-bridge's Pi engine, extended with the stored moved and frozen threads
- Without GIGACHAD_ENGINE_DIR: a running engine service, which the keeper process (`piService.ts`) starts or replaces
- The place resolver, the agent registry, the gigachad tool server and the factory grants
- GIGACHAD_ENGINE_DIR, the preview model pin, GIGACHAD_OWN_THREADS_FILE, GENAI_HOST_BIND_HOST and GENAI_HOST_PORT
- The `perf` recorder, which records engine calls once the process entry started it

Provides:
- Engine calls, setup resolution, the list of agents, skill lookup and images over HTTP, live events over a websocket
- The same guarded and refreshed connection for genai-host's own tool server
- A notice to one listener for each thread deleted through the HTTP call route or after a failed grant binding
- A log line for each engine call slower than 5 seconds, and a perf record `engine.call` for each but `awaitTurn`, `btw` and `handoff`
- The address genai-host listens on

Invariants:
- A new engine method reaches the backend only when it is on the callable list; setting a thread's definition is never open to HTTP
- A method whose agent process needs the thread's current setup must be on the process-starting list; `rewind` and `removeTurn` are not
- A thread started with a role takes harness, model and thinking from the resolved setup; naming them at top level is refused
- Every engine call through the call route or from the tool server passes the own-threads guard, when set, before the refresh and the engine
- A failed call or event stream keeps the shared connection: closing it would fail the other threads' calls
- Tool grants are issued before the thread is created and revoked when creating or binding fails
- The slow-call log never holds a call's arguments, which contain user text
- This process never starts or replaces the shared engine service

State:
- The lazy engine connection all threads share, forgotten only when connecting failed

Facts:
- Refresh of a thread's setup and plugin lookup exist only once `serveTools` was called with the thread records; the server wires this after the tool host started
- The connection handed to the tool server is a Proxy typed as `Engine` that has only the callable methods, `image` and `setAgent`; `events`, `capabilities` and `close` are undefined on it
- With a preview pin, an idle thread on a model neither pinned nor picked is moved to the pinned one before a call that starts its process (not before `commands`)
- When binding a grant fails, the created thread is deleted before the grants are revoked, since a bound factory grant is revoked only by its session
- Bun drops messages once 16 MB wait for a slow reader: the relay waits for drain and closes the socket when a message was dropped
- While no shared engine service runs, a call waits up to 8 seconds, below the backend's 10 second request timeout
- An engine of its own serves none of the moved and frozen threads and runs in this process's group
- Arguments are barely checked: only the method name, that the arguments are a list, and thread creation
- Only `send` decodes base64 images to bytes
- An engine without a listed method throws a plain error naming a wrong harness-bridge version, although harness-bridge is a workspace package

## Directory

- [`genai-host/src/engine/`](../engine.md)

## Imports

- [`deploy/addresses.json`](../../../deploy/addresses.json.md)
- [`genai-host/src/auth.ts`](../auth.ts.md)
- [`genai-host/src/engine/agents.ts`](agents.ts.md)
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
| [`CALL_PATH`](#interface-CALL_PATH) | constant | ×1 | ×1 |  | `genai-host/src/engine/index.ts:132` |
| [`EVENTS_PATH`](#interface-EVENTS_PATH) | constant | ×1 | ×1 |  | `genai-host/src/engine/index.ts:150` |
| [`EngineBridge`](#interface-EngineBridge) | type | ×1 | ×1 |  | `genai-host/src/engine/index.ts:165-184` |
| [`EngineSocketData`](#interface-EngineSocketData) | type | ×1 | ×5 | The data of one `/engine/events` socket; `isAwaitingResume` holds until its resume frame arrived, `stop` ends its… | `genai-host/src/engine/index.ts:159-161` |
| [`createEngineBridge`](#interface-createEngineBridge) | function | ×1 | ×2 |  | `genai-host/src/engine/index.ts:258-606` |
| [`listenAddress`](#interface-listenAddress) | function | ×1 | ×1 | Where this genai-host listens: its server binds it, and an engine of its own calls its gateway there. | `genai-host/src/engine/index.ts:203-209` |
| [`warnWhenSlow`](#interface-warnWhenSlow) | function | ×1 | ×1 | Log `label` when it took longer than `SLOW_REQUEST_MS` since `started`, a `performance.now()` time. | `genai-host/src/engine/index.ts:609-612` |
| [`EngineBridgeOptions`](#interface-EngineBridgeOptions) | interface | ×0 | ×0 | A bridge over `connect`, called lazily on first use and again after it failed; roles are read from `rolesDirectory`;… | `genai-host/src/engine/index.ts:241-256` |

<a id="interface-CALL_PATH"></a>

**`CALL_PATH`** · `genai-host/src/engine/index.ts:132` · constant · ×1 files · ×1 uses

```ts
export const CALL_PATH
```

<a id="interface-EVENTS_PATH"></a>

**`EVENTS_PATH`** · `genai-host/src/engine/index.ts:150` · constant · ×1 files · ×1 uses

```ts
export const EVENTS_PATH
```

<a id="interface-EngineBridge"></a>

**`EngineBridge`** · `genai-host/src/engine/index.ts:165-184` · type · ×1 files · ×1 uses

```ts
export type EngineBridge
```

<a id="interface-EngineSocketData"></a>

**`EngineSocketData`** · `genai-host/src/engine/index.ts:159-161` · type · ×1 files · ×5 uses

```ts
export type EngineSocketData
```

The data of one `/engine/events` socket; `isAwaitingResume` holds until its resume frame arrived, `stop` ends its
engine iteration, `drained` goes on with a relay that waits for the reader.

<a id="interface-createEngineBridge"></a>

**`createEngineBridge`** · `genai-host/src/engine/index.ts:258-606` · function · ×1 files · ×2 uses

```ts
export function createEngineBridge({
  engineDirectory = process.env.GIGACHAD_ENGINE_DIR,
  perfInstance,
  connect = engineDirectory ? () => connectOwnEngine(engineDirectory, perfInstance) : connectPiThreads,
  rolesDirectory = ROLES_DIRECTORY,
  globalPlaceFile,
  previewPin: givenPin = PREVIEW_PIN,
  factoryGrants = createFactoryGrants(),
  configVersions = configVersionStore(),
  ownThreadsFile = process.env.GIGACHAD_OWN_THREADS_FILE,
  skillLibrary,
  agentsDirectory,
  promptsDirectory,
  installed,
  connectorLayer,
}: EngineBridgeOptions = {}): EngineBridge
```

<a id="interface-listenAddress"></a>

**`listenAddress`** · `genai-host/src/engine/index.ts:203-209` · function · ×1 files · ×1 uses

```ts
export function listenAddress(): { hostname: string; port: number }
```

Where this genai-host listens: its server binds it, and an engine of its own calls its gateway there.

<a id="interface-warnWhenSlow"></a>

**`warnWhenSlow`** · `genai-host/src/engine/index.ts:609-612` · function · ×1 files · ×1 uses

```ts
export function warnWhenSlow(label: string, started: number, outcome: string | number): void
```

Log `label` when it took longer than `SLOW_REQUEST_MS` since `started`, a `performance.now()` time.

<a id="interface-EngineBridgeOptions"></a>

**`EngineBridgeOptions`** · `genai-host/src/engine/index.ts:241-256` · interface · ×0 files · ×0 uses

```ts
export interface EngineBridgeOptions
```

A bridge over `connect`, called lazily on first use and again after it failed;
roles are read from `rolesDirectory`; `globalPlaceFile` is the global place file (undefined: harness-bridge's default, null: none);
`previewPin` decides the model of every thread start and model change, with a thinking level it has (default: this genai-host's, null: none);
`factoryGrants` holds agent-factory's grants; `configVersions` each thread's last applied config version
(default: in memory); `ownThreadsFile` lists the only threads that may be changed (unset or empty: every thread may);
`engineDirectory` holds an engine of this genai-host's own (unset or empty: the machine's shared one), which the default `connect` reaches;
`skillLibrary`, `agentsDirectory` and `promptsDirectory` are the folders of the user's skills, agents and the prompts
agents name (default: harness-bridge's); `installed` is the source of the installed agents (default: the machine's
library). `connectorLayer` gives agents the connectors they name. `perfInstance` is handed to an engine of its own.
