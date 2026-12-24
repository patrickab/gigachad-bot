# `genai-host/src/server.ts`

Starts genai-host, the local service that gives the backend models, agent threads, agent tools and memory.
Entry: genai-host service

The Python backend cannot run models or agents itself; it talks to this service over the local machine. At start it loads the tokens, opens the tool server on a port of its own, connects that server with the agent engine and then serves every route behind one access check.

Consumes:
- The installed pi command, whose version is read once at start
- The full and gateway token files
- The backend's thread records, to refresh a thread's setup before its turn
- GENAI_HOST_BIND_HOST and GENAI_HOST_PORT, by default 127.0.0.1:8300

Provides:
- The model gateway and usage, agent engine routes and events, memory routes, tool secrets and the browser stream
- A health answer with Pi's version, which redeploy.sh compares with the installed Pi
- Log lines for requests over five seconds and for a blocked event loop

Invariants:
- Every route, health and sockets included, passes the origin and token check first
- Factory grants and thread config versions lie beside the tool server's token state, so development and production never share them

State:
- factory-grants.json and thread-config-versions.pi.json in the tool state directory

Facts:
- The slow-request log leaves out `/engine/call`: the engine bridge logs those calls itself, by method, and a second line would repeat them
- It exits with an error at start when pi cannot be run or the tool server cannot open
- The Pi version is fixed at start: after a Pi update health reports the old one until a restart
- One websocket handler serves engine events and the browser stream; the socket's data decides which one gets a frame
- The config versions file is named for Pi so that versions recorded under the retired engine never count as applied
- Deleting a thread also closes its browser; idle browsers are looked for once a minute

## Directory

- [`genai-host/src/`](../src.md)

## Imports

- [`genai-host/src/auth.ts`](auth.ts.md)
- [`genai-host/src/engine/factoryGrants.ts`](engine/factoryGrants.ts.md)
- [`genai-host/src/engine/index.ts`](engine/index.ts.md)
- [`genai-host/src/engine/threadSetup.ts`](engine/threadSetup.ts.md)
- [`genai-host/src/gateway/completionBridge.ts`](gateway/completionBridge.ts.md)
- [`genai-host/src/gateway/index.ts`](gateway/index.ts.md)
- [`genai-host/src/memory/routes.ts`](memory/routes.ts.md)
- [`genai-host/src/tools/backend.ts`](tools/backend.ts.md)
- [`genai-host/src/tools/browserSessions.ts`](tools/browserSessions.ts.md)
- [`genai-host/src/tools/browserStream.ts`](tools/browserStream.ts.md)
- [`genai-host/src/tools/childEnv.ts`](tools/childEnv.ts.md)
- [`genai-host/src/tools/host.ts`](tools/host.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Health`](#interface-Health) | type | ×0 | ×0 | What `GET /health` answers: redeploy.sh compares `piVersion` with the installed Pi. | `genai-host/src/server.ts:50` |
| [`ServerOptions`](#interface-ServerOptions) | type | ×0 | ×0 |  | `genai-host/src/server.ts:52-61` |
| [`piVersion`](#interface-piVersion) | function | ×0 | ×0 | The version `piBin --version` reports (its last word). | `genai-host/src/server.ts:97-102` |
| [`startServer`](#interface-startServer) | function | ×0 | ×0 | Serve every route behind the Origin and bearer check (C3, C1). | `genai-host/src/server.ts:105-152` |
| [`watchEventLoop`](#interface-watchEventLoop) | function | ×0 | ×0 | Logs every time the event loop was blocked for longer than `LOOP_STALL_MS`: every request waits on it, so a synchronous… | `genai-host/src/server.ts:84-94` |

<a id="interface-Health"></a>

**`Health`** · `genai-host/src/server.ts:50` · type · ×0 files · ×0 uses

```ts
export type Health
```

What `GET /health` answers: redeploy.sh compares `piVersion` with the installed Pi.

<a id="interface-ServerOptions"></a>

**`ServerOptions`** · `genai-host/src/server.ts:52-61` · type · ×0 files · ×0 uses

```ts
export type ServerOptions
```

<a id="interface-piVersion"></a>

**`piVersion`** · `genai-host/src/server.ts:97-102` · function · ×0 files · ×0 uses

```ts
export async function piVersion(piBin: string): Promise<string>
```

The version `piBin --version` reports (its last word).

<a id="interface-startServer"></a>

**`startServer`** · `genai-host/src/server.ts:105-152` · function · ×0 files · ×0 uses

```ts
export function startServer({
  hostname,
  port,
  tokens,
  health,
  engine = createEngineBridge(),
  tools,
  browserSessions,
}: ServerOptions): Server<SocketData>
```

Serve every route behind the Origin and bearer check (C3, C1).

<a id="interface-watchEventLoop"></a>

**`watchEventLoop`** · `genai-host/src/server.ts:84-94` · function · ×0 files · ×0 uses

```ts
export function watchEventLoop(log: (message: string) => void = console.warn, clock: () => number = () => performance.now()): () => void
```

Logs every time the event loop was blocked for longer than `LOOP_STALL_MS`: every request waits on it, so a
synchronous job that stalls it shows up here and not as a slow route.
