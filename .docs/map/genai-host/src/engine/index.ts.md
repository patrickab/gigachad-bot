# `genai-host/src/engine/index.ts`

Serves the agent engine to the backend over HTTP and websocket: threads, turns, live events, images and skills.

The backend never talks to the agent engine directly; it calls this bridge. Beyond passing calls through, it turns a role name into the full setup of a new thread (model, tools, instructions), hands out the thread's tool access, and lets a thread's setup be refreshed before a turn starts.

Consumes:
- harness-bridge's Pi engine, extended with the stored moved and frozen threads
- A running engine service, which the keeper process (`piService.ts`) starts or replaces, and the factory too when its machine settings (`agents.yaml`) configure an engine
- The place resolver, which combines role, project and user settings into a thread's setup
- The gigachad tool server and the factory grants, for a thread's tool access
- GIGACHAD_PREVIEW_MODEL, set for task and review previews of the app, and GIGACHAD_OWN_THREADS_FILE, set for a workspace's live preview

Provides:
- Engine calls, setup resolution, skill lookup and images over HTTP, live events over a websocket
- The same guarded and refreshed connection for genai-host's own tool server, so there is no second one
- A notice to one listener for each thread deleted through the HTTP call route or after a failed grant binding
- A log line for each engine call slower than 5 seconds, by method and outcome

Invariants:
- A new engine method reaches the backend only when it is added to the callable list; setting a thread's definition is never open to HTTP
- A method whose agent process needs the thread's current setup must be on the process-starting list too; one off it that starts a process, such as `rewind`, runs with the setup last applied
- A thread started with a role takes harness, model and thinking from the resolved setup; naming them at top level is refused
- Every engine call through the HTTP call route or from the tool server passes the own-threads guard, when one is set, before the refresh and the engine; the image route and the event sockets pass none
- A failed call keeps the shared connection whatever its code: closing it would fail the other threads' calls and streams
- Tool grants are issued before the thread is created and revoked when creating or binding fails
- The event cursor travels in the first websocket frame, never in the URL
- This process never starts or replaces the engine service: its turns would end with genai-host's next restart
- The slow-call log never holds a call's arguments, which contain user text

State:
- The lazy engine connection all threads share, dropped when connecting failed or an event stream failed `unavailable`, so the next use reconnects

Facts:
- An event stream failing `unavailable` drops the connection because the engine's client reopens a lost socket for calls only; it drops only the connection that stream used, so a late failure leaves a newer one alone
- A stream failing `unavailable` for a reason of its own, such as an id unknown to Pi while the frozen threads are unreadable, still closes the shared connection
- The internal connection skips what the HTTP call route adds: role resolution, tool grants, the preview model pin, base64 image decoding, and on a deletion the token revocation and the notice
- The result of a websocket send is not checked and no backpressure limit is set, so Bun's default holds: past 16 MB buffered for a socket, events are dropped without a sign
- While no engine service runs, a call waits up to 8 seconds for the keeper to bring one up; the wait stays below the backend's 10 second request timeout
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
| [`CALL_PATH`](#interface-CALL_PATH) | constant | ×1 | ×1 |  | `genai-host/src/engine/index.ts:113` |
| [`EVENTS_PATH`](#interface-EVENTS_PATH) | constant | ×1 | ×1 |  | `genai-host/src/engine/index.ts:130` |
| [`EngineBridge`](#interface-EngineBridge) | type | ×1 | ×1 |  | `genai-host/src/engine/index.ts:145-164` |
| [`EngineSocketData`](#interface-EngineSocketData) | type | ×1 | ×4 | The data of one `/engine/events` socket; `isAwaitingResume` holds until its resume frame arrived, `stop` ends its… | `genai-host/src/engine/index.ts:139-141` |
| [`createEngineBridge`](#interface-createEngineBridge) | function | ×1 | ×2 |  | `genai-host/src/engine/index.ts:194-485` |
| [`warnWhenSlow`](#interface-warnWhenSlow) | function | ×1 | ×1 | Log `label` when it took longer than `SLOW_REQUEST_MS` since `started`, a `performance.now()` time. | `genai-host/src/engine/index.ts:488-491` |
| [`EngineBridgeOptions`](#interface-EngineBridgeOptions) | interface | ×0 | ×0 | A bridge over `connect`, called lazily on first use and again after it failed or an event stream failed `unavailable`;… | `genai-host/src/engine/index.ts:183-192` |

<a id="interface-CALL_PATH"></a>

**`CALL_PATH`** · `genai-host/src/engine/index.ts:113` · constant · ×1 files · ×1 uses

```ts
export const CALL_PATH
```

<a id="interface-EVENTS_PATH"></a>

**`EVENTS_PATH`** · `genai-host/src/engine/index.ts:130` · constant · ×1 files · ×1 uses

```ts
export const EVENTS_PATH
```

<a id="interface-EngineBridge"></a>

**`EngineBridge`** · `genai-host/src/engine/index.ts:145-164` · type · ×1 files · ×1 uses

```ts
export type EngineBridge
```

<a id="interface-EngineSocketData"></a>

**`EngineSocketData`** · `genai-host/src/engine/index.ts:139-141` · type · ×1 files · ×4 uses

```ts
export type EngineSocketData
```

The data of one `/engine/events` socket; `isAwaitingResume` holds until its resume frame arrived, `stop` ends its
engine iteration.

<a id="interface-createEngineBridge"></a>

**`createEngineBridge`** · `genai-host/src/engine/index.ts:194-485` · function · ×1 files · ×2 uses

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

<a id="interface-warnWhenSlow"></a>

**`warnWhenSlow`** · `genai-host/src/engine/index.ts:488-491` · function · ×1 files · ×1 uses

```ts
export function warnWhenSlow(label: string, started: number, outcome: string | number): void
```

Log `label` when it took longer than `SLOW_REQUEST_MS` since `started`, a `performance.now()` time.

<a id="interface-EngineBridgeOptions"></a>

**`EngineBridgeOptions`** · `genai-host/src/engine/index.ts:183-192` · interface · ×0 files · ×0 uses

```ts
export interface EngineBridgeOptions
```

A bridge over `connect`, called lazily on first use and again after it failed or an event stream failed `unavailable`;
roles are read from `rolesDirectory`; `globalPlaceFile` is the global place file (undefined: harness-bridge's default, null: none);
`pinnedModel` replaces the model of every thread start and model change, with a thinking level it has;
`factoryGrants` holds agent-factory's grants; `configVersions` each thread's last applied config version
(default: in memory); `ownThreadsFile` lists the only threads that may be changed (unset or empty: every thread may);
`skillLibrary` is the folder of the user's skills (default: harness-bridge's).
