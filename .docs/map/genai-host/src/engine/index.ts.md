# `genai-host/src/engine/index.ts`

Serves the agent engine to the backend over HTTP and websocket: threads, turns, live events, agents, images and skills.

The backend never talks to the agent engine directly; it calls this bridge. Beyond passing calls through, it turns a role name and an optional agent into the full setup of a new thread (model, tools, instructions), hands out the thread's tool access, and lets a thread's setup be refreshed before a turn starts.

Consumes:
- harness-bridge's Pi engine, extended with the stored moved and frozen threads
- Without GIGACHAD_ENGINE_DIR: a running engine service, which the keeper process (`piService.ts`) starts or replaces, and the factory too when its machine settings (`agents.yaml`) configure an engine
- The engine's client reopening a lost socket at the next call or event subscription, so the bridge keeps a connection once it connected
- The place resolver, which combines role, project, agent and user settings into a thread's setup
- The agent registry (`agents.ts`), which gets the bridge's engine to look up the models agents name and, when the caller passes one, the layer kind that gives agents their connectors
- The gigachad tool server and the factory grants, for a thread's tool access
- GIGACHAD_ENGINE_DIR, an absolute folder for an engine of this genai-host's own; unset or empty means the machine's shared engine
- GIGACHAD_PREVIEW_MODEL, set for task and review previews of the app, and GIGACHAD_OWN_THREADS_FILE, set for a workspace's live preview
- GENAI_HOST_BIND_HOST and GENAI_HOST_PORT, by default development's genai-host address in `deploy/addresses.json`
- The `perf` package's recorder, which records engine calls once the process entry started it

Provides:
- Engine calls, setup resolution, the list of agents, skill lookup and images over HTTP, live events over a websocket
- The same guarded and refreshed connection for genai-host's own tool server, so there is no second one
- A notice to one listener for each thread deleted through the HTTP call route or after a failed grant binding
- A log line for each engine call slower than 5 seconds, by method and outcome
- The address genai-host listens on, which `server.ts` binds and an engine of its own calls for the model gateway
- A perf record of area `engine.call` for each engine call by method, `ok` or `error`, except `awaitTurn`, `btw` and `handoff`

Invariants:
- A new engine method reaches the backend only when it is added to the callable list; setting a thread's definition is never open to HTTP
- A method whose agent process needs the thread's current setup must be on the process-starting list too; one off it that starts a process, such as `rewind`, runs with the setup last applied
- A thread started with a role takes harness, model and thinking from the resolved setup; naming them at top level is refused
- A thread started without a role takes no agent: naming one is refused
- Every engine call through the HTTP call route or from the tool server passes the own-threads guard, when one is set, before the refresh and the engine; the image route, the event sockets and the agent registry's model lookup pass none
- A failed call or event stream keeps the shared connection whatever its code: closing it would fail the other threads' calls and streams
- Tool grants are issued before the thread is created and revoked when creating or binding fails
- The event cursor travels in the first websocket frame, never in the URL
- This process never starts or replaces the shared engine service: its turns would end with genai-host's next restart
- An engine of its own runs in this process's group: whoever ends genai-host has to signal the group, else the service stays
- The slow-call log never holds a call's arguments, which contain user text
- A method that waits for a model gets no `engine.call` record: the Pi service records it as `model.call`, and an engine record would count model time as own time

State:
- The lazy engine connection all threads share, forgotten only when connecting failed, so the next use connects anew; `close` closes it

Facts:
- An engine of its own keeps its sessions in the folder's `sessions` and its state in `state`, uses the owner's Pi logins, reaches this genai-host's gateway, and serves none of the moved and frozen threads
- A restart of genai-host by its process group ends the running turns of an engine of its own; its sessions stay
- An agent that is unknown or broken is refused before any grant is issued and creates no thread
- Listing agents asks the engine only for agents that name a model by alias, and still answers when that lookup fails
- An event stream that fails gets an error frame and its socket closed; the other streams and calls go on
- The internal connection skips what the HTTP call route adds: role and agent resolution, tool grants, the preview model pin, base64 image decoding, and on a deletion the token revocation and the notice
- Bun drops messages once 16 MB wait for a slow reader: the relay therefore waits for the socket to drain, and closes it when a message was dropped so that the reader resumes from its last cursor
- While no shared engine service runs, a call waits up to 8 seconds for the keeper to bring one up; the wait stays below the backend's 10 second request timeout
- `awaitTurn` is left out of the slow-call log, since it waits for a turn's end by design
- `server.ts` leaves the call route out of its own slow-request log, because the call is logged here by method
- Arguments and results are passed on with little check of their shape: beyond thread creation, only the method name and that the arguments are a list are validated
- An error body carries capability, field and harness but never the conflict reason; an error frame on the socket carries only code and message
- Without GIGACHAD_OWN_THREADS_FILE there is no own-threads guard: every thread of the shared engine may be changed
- Images leave as bytes under their id, but the images of a sent message arrive as base64; only `send` decodes them, so an image in a `btw` or `handoff` message reaches the engine as a string
- When binding a grant fails, the thread already created is deleted before the grants are revoked, since a bound factory grant is revoked only by its session; a failed deletion is logged and the caller gets the bind's error
- Sending, injecting context, running or listing commands, `btw` and `handoff` first wait for the setup refresh; `rewind` and `removeTurn` may start an agent process without it; frozen threads skip it
- With a preview model set, thread starts and model changes over HTTP and the setup refresh use that model, whatever was asked
- With `resume=1` no event is sent until the client's first frame; without it events start from now
- An engine without a listed method fails as a broken install, never as an unsupported feature
- A wrong engine token answers 502, since that is genai-host's fault and not the caller's
- The `perfInstance` option reaches only an engine of its own, as GIGACHAD_PERF_INSTANCE in its service's environment: the recording start removed the variable from this process's environment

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
| [`createEngineBridge`](#interface-createEngineBridge) | function | ×1 | ×2 |  | `genai-host/src/engine/index.ts:258-602` |
| [`listenAddress`](#interface-listenAddress) | function | ×1 | ×1 | Where this genai-host listens: its server binds it, and an engine of its own calls its gateway there. | `genai-host/src/engine/index.ts:203-209` |
| [`warnWhenSlow`](#interface-warnWhenSlow) | function | ×1 | ×1 | Log `label` when it took longer than `SLOW_REQUEST_MS` since `started`, a `performance.now()` time. | `genai-host/src/engine/index.ts:605-608` |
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

**`createEngineBridge`** · `genai-host/src/engine/index.ts:258-602` · function · ×1 files · ×2 uses

```ts
export function createEngineBridge({
  engineDirectory = process.env.GIGACHAD_ENGINE_DIR,
  perfInstance,
  connect = engineDirectory ? () => connectOwnEngine(engineDirectory, perfInstance) : connectPiThreads,
  rolesDirectory = ROLES_DIRECTORY,
  globalPlaceFile,
  pinnedModel = PREVIEW_MODEL,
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

**`warnWhenSlow`** · `genai-host/src/engine/index.ts:605-608` · function · ×1 files · ×1 uses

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
`pinnedModel` replaces the model of every thread start and model change, with a thinking level it has;
`factoryGrants` holds agent-factory's grants; `configVersions` each thread's last applied config version
(default: in memory); `ownThreadsFile` lists the only threads that may be changed (unset or empty: every thread may);
`engineDirectory` holds an engine of this genai-host's own (unset or empty: the machine's shared one), which the default `connect` reaches;
`skillLibrary`, `agentsDirectory` and `promptsDirectory` are the folders of the user's skills, agents and the prompts
agents name (default: harness-bridge's); `installed` is the source of the installed agents (default: the machine's
library). `connectorLayer` gives agents the connectors they name. `perfInstance` is handed to an engine of its own.
