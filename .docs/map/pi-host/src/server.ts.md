# `pi-host/src/server.ts`

pi-host's Bun HTTP+WS server entry: auth, then gateway, media, engine bridge, supervisor, catalog, factory routes.
Entry: pi-host service

Consumes:
- PI_HOST_BIND_HOST, port, token files
- LocalHost
- The engine bridge (engine/index.ts), default a lazy one connecting to the t3 engine

Provides:
- /ws and /engine/events upgrades, /health, route chain gateway→media→engine→supervisor→catalog→factory
- startServer with an optional engine bridge (tests inject one or get the lazy default)

Invariants:
- One socket handler serves supervisor and engine sockets, told apart by their socket data (isEngineSocket)
- Every route, engine routes included, passes the Origin and bearer check first

## Directory

- [`pi-host/src/`](../src.md)

## Imports

- [`pi-host/src/auth.ts`](auth.ts.md)
- [`pi-host/src/catalog/index.ts`](catalog/index.ts.md)
- [`pi-host/src/factory.ts`](factory.ts.md)
- [`pi-host/src/gateway/index.ts`](gateway/index.ts.md)
- [`pi-host/src/gateway/omp.ts`](gateway/omp.ts.md)
- [`pi-host/src/host/local/index.ts`](host/local/index.ts.md)
- [`pi-host/src/media.ts`](media.ts.md)
- [`pi-host/src/supervisor/config.ts`](supervisor/config.ts.md)
- [`pi-host/src/supervisor/index.ts`](supervisor/index.ts.md)
- [`pi-host/src/supervisor/resume.ts`](supervisor/resume.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ServerOptions`](#interface-ServerOptions) | type | ×0 | ×0 |  | `pi-host/src/server.ts:24` |
| [`startServer`](#interface-startServer) | function | ×0 | ×0 | Serve every route behind the Origin and bearer check (C3, C1). | `pi-host/src/server.ts:49-78` |
| [`watchEventLoop`](#interface-watchEventLoop) | function | ×0 | ×0 | Logs every time the event loop was blocked for longer than `LOOP_STALL_MS`: every request waits on it, so a synchronous… | `pi-host/src/server.ts:36-46` |

<a id="interface-ServerOptions"></a>

**`ServerOptions`** · `pi-host/src/server.ts:24` · type · ×0 files · ×0 uses

```ts
export type ServerOptions
```

<a id="interface-startServer"></a>

**`startServer`** · `pi-host/src/server.ts:49-78` · function · ×0 files · ×0 uses

```ts
export function startServer({ hostname, port, tokens, supervisor }: ServerOptions): Server<SocketData>
```

Serve every route behind the Origin and bearer check (C3, C1).

<a id="interface-watchEventLoop"></a>

**`watchEventLoop`** · `pi-host/src/server.ts:36-46` · function · ×0 files · ×0 uses

```ts
export function watchEventLoop(log: (message: string) => void = console.warn, clock: () => number = () => performance.now()): () => void
```

Logs every time the event loop was blocked for longer than `LOOP_STALL_MS`: every request waits on it, so a
synchronous job that stalls it shows up here and not as a slow route.
