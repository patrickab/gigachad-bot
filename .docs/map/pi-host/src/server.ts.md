# `pi-host/src/server.ts`

pi-host's Bun HTTP+WS server entry: auth, then the gateway, engine, memory, tool server and browser stream routes.
Entry: pi-host service

Startup reads the installed Pi's version once for /health, starts the tool host over the engine bridge's connection, then the server and the event-loop watch. pi-host runs no Pi sessions (threads run in the t3 engine) and serves no factory route (the backend runs the factory CLI); the engine bridge calls the factory CLI only for agent-factory tool grants.

Consumes:
- PI_HOST_BIND_HOST, PI_HOST_PORT (default 8300), PI_HOST_PI_BIN (default pi), full and gateway token files (auth.ts)
- engine bridge (incl. onSessionDeleted), tool host, gateway, Memory window routes (memory/routes.ts), browser stream route (tools/browserStream.ts)
- production browserSessions (tools/browserSessions.ts), shared with the browser tool

Provides:
- /engine/events and /browser/stream upgrades, /health {ok, piVersion}, route chain gateway→engine→memory→tools, else 404
- startServer (optional browserSessions option), watchEventLoop, piVersion

Invariants:
- Every route passes the Origin and bearer check first; /memory/* needs the full token
- One Bun websocket handler serves both socket kinds; a socket's data key (engineEvents or browserStream) picks the handler
- /browser/stream answers 404 unless startServer got browserSessions; main passes the real ones
- Main closes a deleted thread's browser via onSessionDeleted; a close rejection is logged, never unhandled; shutdown leaves browsers running
- Main exits 1 when `pi --version` or the tool server fails at start

## Directory

- [`pi-host/src/`](../src.md)

## Imports

- [`pi-host/src/auth.ts`](auth.ts.md)
- [`pi-host/src/engine/index.ts`](engine/index.ts.md)
- [`pi-host/src/gateway/index.ts`](gateway/index.ts.md)
- [`pi-host/src/gateway/omp.ts`](gateway/omp.ts.md)
- [`pi-host/src/memory/routes.ts`](memory/routes.ts.md)
- [`pi-host/src/tools/browserSessions.ts`](tools/browserSessions.ts.md)
- [`pi-host/src/tools/browserStream.ts`](tools/browserStream.ts.md)
- [`pi-host/src/tools/childEnv.ts`](tools/childEnv.ts.md)
- [`pi-host/src/tools/host.ts`](tools/host.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Health`](#interface-Health) | type | ×0 | ×0 | What `GET /health` answers: redeploy.sh compares `piVersion` with the installed Pi. | `pi-host/src/server.ts:38` |
| [`ServerOptions`](#interface-ServerOptions) | type | ×0 | ×0 |  | `pi-host/src/server.ts:40-49` |
| [`piVersion`](#interface-piVersion) | function | ×0 | ×0 | The version `piBin --version` reports (its last word). | `pi-host/src/server.ts:81-86` |
| [`startServer`](#interface-startServer) | function | ×0 | ×0 | Serve every route behind the Origin and bearer check (C3, C1). | `pi-host/src/server.ts:89-135` |
| [`watchEventLoop`](#interface-watchEventLoop) | function | ×0 | ×0 | Logs every time the event loop was blocked for longer than `LOOP_STALL_MS`: every request waits on it, so a synchronous… | `pi-host/src/server.ts:68-78` |

<a id="interface-Health"></a>

**`Health`** · `pi-host/src/server.ts:38` · type · ×0 files · ×0 uses

```ts
export type Health
```

What `GET /health` answers: redeploy.sh compares `piVersion` with the installed Pi.

<a id="interface-ServerOptions"></a>

**`ServerOptions`** · `pi-host/src/server.ts:40-49` · type · ×0 files · ×0 uses

```ts
export type ServerOptions
```

<a id="interface-piVersion"></a>

**`piVersion`** · `pi-host/src/server.ts:81-86` · function · ×0 files · ×0 uses

```ts
export async function piVersion(piBin: string): Promise<string>
```

The version `piBin --version` reports (its last word).

<a id="interface-startServer"></a>

**`startServer`** · `pi-host/src/server.ts:89-135` · function · ×0 files · ×0 uses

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

**`watchEventLoop`** · `pi-host/src/server.ts:68-78` · function · ×0 files · ×0 uses

```ts
export function watchEventLoop(log: (message: string) => void = console.warn, clock: () => number = () => performance.now()): () => void
```

Logs every time the event loop was blocked for longer than `LOOP_STALL_MS`: every request waits on it, so a
synchronous job that stalls it shows up here and not as a slow route.
