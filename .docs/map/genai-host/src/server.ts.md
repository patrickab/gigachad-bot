# `genai-host/src/server.ts`

Starts genai-host, the local service that gives the backend models, agent threads, agent tools and memory.
Entry: genai-host service

The Python backend reaches models and agents through this service on the local machine. At start it loads the tokens, opens the tool server on a port of its own, connects that server with the agent engine and then serves every route behind one access check.

Consumes:
- The installed pi command, whose version is read once at start
- The full and gateway token files
- The backend's thread records, to refresh a thread's setup before its turn
- The backend's internal `claude-accounts` route, which stores the login of a further Claude subscription
- The library of installed items and Pi's connector logins, from which the connectors' layer and login kinds are made
- The catalogues of the agent-catalogues package and the owner's agent files, which the store's routes list beside the library
- The listen address the engine bridge works out from GENAI_HOST_BIND_HOST and GENAI_HOST_PORT, by default 127.0.0.1:8300
- GIGACHAD_PERF_INSTANCE, read at the process entry before the `perf` recorder removes it, and handed to the engine bridge

Provides:
- The model gateway and usage, agent engine routes and events, memory routes, the Findings panel's routes, tool secrets and the browser stream
- The store's routes under `/library`: list, detail, install, update and removal of agents, skills and connectors
- A health answer with Pi's version, which redeploy.sh compares with the installed Pi
- Renewal of a Pi login
- The sign-in, sign-out and listing of every login kind under `/logins`: Pi's model providers, the adding of a further Claude subscription and the installed connectors
- Log lines for requests over five seconds and for an event loop blocked for more than one second
- The tmux socket and session of a thread's running terminal processes, null when none runs, for the backend's floating terminal
- The zettelkasten's routes under `/zettelkasten`
- Each request to the main port runs under the trace of its `X-Trace-Id`, so engine calls are recorded with it
- Perf records of event-loop stalls and samples of the loop's lag, when started as the process entry with an instance set

Invariants:
- Every route, health and sockets included, passes the origin and token check first; the gateway token opens the model gateway's `/v1/*` only
- Factory grants and thread config versions lie beside the tool server's token state; development and production keep them apart because production's unit sets a GIGACHAD_TOOLS_STATE_DIR of its own
- The connectors' layer kind and login kind come from one `connectorKinds` call, so they share what was learned about servers that need no login
- The store's routes, the connector logins and the agents a thread can choose use the one library instance of `engine/agents.ts`
- The tool server is handed to the engine bridge with nothing awaited after the tool host started: stored messages between sessions can start turns at once, and those need the bridge's thread setup
- Shutdown marks zettelkasten note writes as interrupted before it closes the tool server and the engine, so the next start finishes them
- The perf recording starts before its event-loop watch, which does nothing while recording is off, and only at the process entry

State:
- factory-grants.json and thread-config-versions.pi.json in the tool state directory

Facts:
- A backend refusal to store a Claude login fails the sign-in with the backend's text, cut out of `BackendError`'s message by removing its `backend POST <path>: ` prefix; other failures show the flow's general text
- The websocket handler sets no backpressure limit and forwards Bun's drain callback to engine sockets only: a browser stream socket never gets it
- It exits with an error at start when pi cannot be run or the tool server cannot open, also when the stored messages between sessions cannot be opened
- The Pi version is fixed at start: after a Pi update health reports the old one until a restart
- It hands the machine's real browsers and terminals to the tool host and tells it of each deleted session; the tool host decides when they end
- Slow engine calls are missing from the request log here, because the engine bridge logs them itself by method
- One websocket handler serves engine events and the browser stream; the socket's data decides which one gets a frame
- The config versions file is named for Pi so that versions recorded under the retired engine never count as applied
- `/logins/renew` is answered here, before the shared sign-in flow of `logins.ts` sees a request
- `Bun.spawn` without `env` still hands a child the removed GIGACHAD_PERF_INSTANCE: a child that could record needs `env: process.env`
- The exported `watchEventLoop` here logs stalls over one second; the recorder's watch of the same name, imported as `recordEventLoopLag`, records stalls from 200 ms and samples of the tick lag

## Directory

- [`genai-host/src/`](../src.md)

## Imports

- [`genai-host/src/auth.ts`](auth.ts.md)
- [`genai-host/src/engine/agents.ts`](engine/agents.ts.md)
- [`genai-host/src/engine/factoryGrants.ts`](engine/factoryGrants.ts.md)
- [`genai-host/src/engine/index.ts`](engine/index.ts.md)
- [`genai-host/src/engine/threadSetup.ts`](engine/threadSetup.ts.md)
- [`genai-host/src/explorations.ts`](explorations.ts.md)
- [`genai-host/src/gateway/cheapModel.ts`](gateway/cheapModel.ts.md)
- [`genai-host/src/gateway/completionBridge.ts`](gateway/completionBridge.ts.md)
- [`genai-host/src/gateway/index.ts`](gateway/index.ts.md)
- [`genai-host/src/library.ts`](library.ts.md)
- [`genai-host/src/logins.ts`](logins.ts.md)
- [`genai-host/src/memory/routes.ts`](memory/routes.ts.md)
- [`genai-host/src/tools/backend.ts`](tools/backend.ts.md)
- [`genai-host/src/tools/browserSessions.ts`](tools/browserSessions.ts.md)
- [`genai-host/src/tools/browserStream.ts`](tools/browserStream.ts.md)
- [`genai-host/src/tools/childEnv.ts`](tools/childEnv.ts.md)
- [`genai-host/src/tools/host.ts`](tools/host.ts.md)
- [`genai-host/src/tools/process.ts`](tools/process.ts.md)
- [`genai-host/src/tools/zettelkasten.ts`](tools/zettelkasten.ts.md)
- [`genai-host/src/zettelkasten/routes.ts`](zettelkasten/routes.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Health`](#interface-Health) | type | ×0 | ×0 | What `GET /health` answers: redeploy.sh compares `piVersion` with the installed Pi. | `genai-host/src/server.ts:76` |
| [`ServerOptions`](#interface-ServerOptions) | type | ×0 | ×0 |  | `genai-host/src/server.ts:78-91` |
| [`piVersion`](#interface-piVersion) | function | ×0 | ×0 | The version `piBin --version` reports (its last word). | `genai-host/src/server.ts:124-129` |
| [`startServer`](#interface-startServer) | function | ×0 | ×0 | Serve every route behind the Origin and bearer check (C3, C1). | `genai-host/src/server.ts:154-217` |
| [`storeClaudeAccount`](#interface-storeClaudeAccount) | function | ×0 | ×0 | Has the backend keep the login of a further Claude subscription; its refusal becomes the sign-in's. | `genai-host/src/server.ts:143-151` |
| [`watchEventLoop`](#interface-watchEventLoop) | function | ×0 | ×0 | Logs every time the event loop was blocked for longer than `LOOP_STALL_MS`: every request waits on it, so a synchronous… | `genai-host/src/server.ts:111-121` |

<a id="interface-Health"></a>

**`Health`** · `genai-host/src/server.ts:76` · type · ×0 files · ×0 uses

```ts
export type Health
```

What `GET /health` answers: redeploy.sh compares `piVersion` with the installed Pi.

<a id="interface-ServerOptions"></a>

**`ServerOptions`** · `genai-host/src/server.ts:78-91` · type · ×0 files · ×0 uses

```ts
export type ServerOptions
```

<a id="interface-piVersion"></a>

**`piVersion`** · `genai-host/src/server.ts:124-129` · function · ×0 files · ×0 uses

```ts
export async function piVersion(piBin: string): Promise<string>
```

The version `piBin --version` reports (its last word).

<a id="interface-startServer"></a>

**`startServer`** · `genai-host/src/server.ts:154-217` · function · ×0 files · ×0 uses

```ts
export function startServer({
  hostname,
  port,
  tokens,
  health,
  engine = createEngineBridge(),
  tools,
  browserSessions,
  logins,
  libraryRoutes,
}: ServerOptions): Server<SocketData>
```

Serve every route behind the Origin and bearer check (C3, C1).

<a id="interface-storeClaudeAccount"></a>

**`storeClaudeAccount`** · `genai-host/src/server.ts:143-151` · function · ×0 files · ×0 uses

```ts
export async function storeClaudeAccount(requestBackend: BackendRequest, login: OAuthCredential): Promise<void>
```

Has the backend keep the login of a further Claude subscription; its refusal becomes the sign-in's.

<a id="interface-watchEventLoop"></a>

**`watchEventLoop`** · `genai-host/src/server.ts:111-121` · function · ×0 files · ×0 uses

```ts
export function watchEventLoop(log: (message: string) => void = console.warn, clock: () => number = () => performance.now()): () => void
```

Logs every time the event loop was blocked for longer than `LOOP_STALL_MS`: every request waits on it, so a
synchronous job that stalls it shows up here and not as a slow route.
