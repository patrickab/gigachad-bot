# `genai-host/src/engine/index.ts`

Serves the agent engine to the backend over HTTP and websocket: threads, turns, live events, agents, images and skills.

The backend never talks to the agent engine directly; it calls this bridge. Beyond passing calls through, it turns a role name and an optional agent into the full setup of a new thread (model, tools, instructions), hands out the thread's tool access, and refreshes a thread's setup before a turn. genai-host's own tools reach the engine through the same guarded path.

Consumes:
- harness-bridge's Pi engine, extended with the stored moved and frozen threads, and its shortener of long tool outputs in events
- Without GIGACHAD_ENGINE_DIR: a running engine service, which the keeper process (`piService.ts`) starts or replaces
- The place resolver, the agent registry, the gigachad tool server and the factory grants
- GIGACHAD_ENGINE_DIR, the preview model pin, GIGACHAD_OWN_THREADS_FILE, GENAI_HOST_BIND_HOST and GENAI_HOST_PORT

Provides:
- Engine calls, setup resolution, the list of agents, skill lookup and images over HTTP, live events over a websocket
- Live events whose long tool outputs are shortened as in a transcript page
- The same guarded and refreshed connection for genai-host's own tool server
- Cleanup after each deleted thread, whoever asked for it: tool grants, the applied setup version and the tools' hooks
- A log line for each engine call slower than 5 seconds except `awaitTurn`, and a perf record `engine.call` for each but `awaitTurn`, `btw` and `handoff`
- The address genai-host listens on

Invariants:
- A new engine method reaches the backend only when it is on the callable list; setting a thread's definition is not open to HTTP
- A method that can start a thread's agent process must be in PROCESS_STARTING_METHODS, or it skips both the refresh of the setup and, on the tool server's connection, the wait for `serveTools`
- A thread started with a role takes harness, model and thinking from the resolved setup; naming them at top level is refused
- Every engine call through the call route or from the tool server passes the own-threads guard, when set, before the refresh and the engine
- A failed call or event stream keeps the shared connection, since closing it would fail other threads' calls; only a failed connect is tried anew
- Tool grants are issued before the thread is created and revoked when creating or binding fails
- The slow-call log does not hold a call's arguments, which contain user text
- This process does not start or replace the shared engine service

State:
- The lazy engine connection all threads share, forgotten only when connecting failed
- The served tools and their thread setup, set once by `serveTools`
- One output shortener per event socket, which knows the tool calls it has relayed

Facts:
- A tool result whose call did not pass the same event socket (such as one from before a resume) is relayed whole
- `createSession` through `connection` does not resolve a role; only `POST /engine/call` does
- The preview pin is applied to a thread start and a model change on the call route; on either path an idle thread on a model neither pinned nor picked is moved before a call that starts its process (not before `commands`)
- A frozen thread's setup is not refreshed
- A failed lookup of a workspace's plugins counts as none, so a silent backend does not keep a thread from starting
- When binding a grant fails, the new session is deleted before the grants are revoked: the deletion revokes the bound ones by session, the rest are revoked by id
- The event cursor does not travel in the URL; it comes in the client's first frame
- An engine of its own (GIGACHAD_ENGINE_DIR) runs in genai-host's process group, which whoever ends genai-host signals
- The tool server's tools are asked for at each agent resolution, because the server starts after the bridge
- Refresh of a thread's setup and plugin lookup exist only once `serveTools` was called
- Bun drops messages once 16 MiB wait for a slow reader: the relay waits for drain and closes the socket when a message was dropped
- While no shared engine service runs, a call waits up to 8 seconds, below the backend's 10 second request timeout
- An engine of its own serves none of the moved and frozen threads
- Arguments are barely checked: the method name, that the arguments are a list, and thread creation
- The messages of `send` and `sendOnce` alone have their base64 images decoded to bytes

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
| [`CALL_PATH`](#interface-CALL_PATH) | constant | ×1 | ×1 |  | `genai-host/src/engine/index.ts:53` |
| [`EVENTS_PATH`](#interface-EVENTS_PATH) | constant | ×1 | ×1 |  | `genai-host/src/engine/index.ts:72` |
| [`EngineBridge`](#interface-EngineBridge) | type | ×1 | ×1 |  | `genai-host/src/engine/index.ts:105-116` |
| [`EngineSocketData`](#interface-EngineSocketData) | type | ×1 | ×5 |  | `genai-host/src/engine/index.ts:77-87` |
| [`createEngineBridge`](#interface-createEngineBridge) | function | ×1 | ×2 |  | `genai-host/src/engine/index.ts:189-537` |
| [`listenAddress`](#interface-listenAddress) | function | ×1 | ×1 | Where this genai-host listens. | `genai-host/src/engine/index.ts:134-140` |
| [`warnWhenSlow`](#interface-warnWhenSlow) | function | ×1 | ×1 | Logs `label` when it took long; `started` is a `performance.now()` time. | `genai-host/src/engine/index.ts:540-543` |
| [`EngineBridgeOptions`](#interface-EngineBridgeOptions) | interface | ×0 | ×0 |  | `genai-host/src/engine/index.ts:158-187` |
| [`EngineConnection`](#interface-EngineConnection) | type | ×0 | ×0 | The engine as genai-host's own code reaches it: each call connects when needed, and a deletion also cleans up after the… | `genai-host/src/engine/index.ts:92` |
| [`ServedTools`](#interface-ServedTools) | type | ×0 | ×0 | The tool server threads get their tools from, and what its host wants to hear of. | `genai-host/src/engine/index.ts:95-103` |

<a id="interface-CALL_PATH"></a>

**`CALL_PATH`** · `genai-host/src/engine/index.ts:53` · constant · ×1 files · ×1 uses

```ts
export const CALL_PATH
```

<a id="interface-EVENTS_PATH"></a>

**`EVENTS_PATH`** · `genai-host/src/engine/index.ts:72` · constant · ×1 files · ×1 uses

```ts
export const EVENTS_PATH
```

<a id="interface-EngineBridge"></a>

**`EngineBridge`** · `genai-host/src/engine/index.ts:105-116` · type · ×1 files · ×1 uses

```ts
export type EngineBridge
```

<a id="interface-EngineSocketData"></a>

**`EngineSocketData`** · `genai-host/src/engine/index.ts:77-87` · type · ×1 files · ×5 uses

```ts
export type EngineSocketData
```

<a id="interface-createEngineBridge"></a>

**`createEngineBridge`** · `genai-host/src/engine/index.ts:189-537` · function · ×1 files · ×2 uses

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

**`listenAddress`** · `genai-host/src/engine/index.ts:134-140` · function · ×1 files · ×1 uses

```ts
export function listenAddress(): { hostname: string; port: number }
```

Where this genai-host listens.

<a id="interface-warnWhenSlow"></a>

**`warnWhenSlow`** · `genai-host/src/engine/index.ts:540-543` · function · ×1 files · ×1 uses

```ts
export function warnWhenSlow(label: string, started: number, outcome: string | number): void
```

Logs `label` when it took long; `started` is a `performance.now()` time.

<a id="interface-EngineBridgeOptions"></a>

**`EngineBridgeOptions`** · `genai-host/src/engine/index.ts:158-187` · interface · ×0 files · ×0 uses

```ts
export interface EngineBridgeOptions
```

<a id="interface-EngineConnection"></a>

**`EngineConnection`** · `genai-host/src/engine/index.ts:92` · type · ×0 files · ×0 uses

```ts
export type EngineConnection
```

The engine as genai-host's own code reaches it: each call connects when needed, and a deletion also cleans up after the thread.

<a id="interface-ServedTools"></a>

**`ServedTools`** · `genai-host/src/engine/index.ts:95-103` · type · ×0 files · ×0 uses

```ts
export type ServedTools
```

The tool server threads get their tools from, and what its host wants to hear of.
