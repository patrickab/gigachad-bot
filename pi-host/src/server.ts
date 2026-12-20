/**
 * pi-host: Pi session supervisor, completion gateway and usage for gigachad-bot.
 *
 * - Consumes: the pinned `pi` binary, ~/.pi/agent (auth, sessions, extensions), `PI_HOST_BIND_HOST`, `PI_HOST_PORT`,
 *   the full and gateway token files (`auth.ts`)
 * - Provides: the HTTP + WS contract in .docs/pi-migration.md "Architecture", loopback only, bearer token (C1: the gateway
 *   token opens `/v1/*` only); the engine bridge routes `/engine/*` (`engine/index.ts`, contract engine-host-api);
 *   the tool server's `PUT /tools/secret-values/*` (`tools/host.ts`, contract gigachad-tool-server)
 *
 * The tool server (`tools/host.ts`) runs on its own port for pi-host's lifetime, over the engine bridge's connection;
 * the bridge issues threads' tool grants on it.
 *
 * One `Host` (M23, `LocalHost` for this machine) serves the supervisor and the catalog. The factory routes run the
 * factory CLI once per request (`factory.ts`): a factory update never needs a pi-host restart.
 */
import type { Server, ServerWebSocket, WebSocketHandler } from "bun";
import { authorize, loadToken, stateDir, type Tokens } from "./auth.ts";
import { handleCatalog } from "./catalog/index.ts";
import { createEngineBridge, EVENTS_PATH, isEngineSocket, type EngineBridge, type EngineSocketData } from "./engine/index.ts";
import { handleFactory } from "./factory.ts";
import { handleGateway } from "./gateway/index.ts";
import { stopOmp } from "./gateway/omp.ts";
import { startToolHost, type ToolHost } from "./tools/host.ts";
import { handleMedia } from "./media.ts";
import { LocalHost } from "./host/local/index.ts";
import { loadConfig } from "./supervisor/config.ts";
import { ResumeState } from "./supervisor/resume.ts";
import { createSupervisor, type SocketData, type Supervisor } from "./supervisor/index.ts";

export type ServerOptions = { hostname: string; port: number; tokens: Tokens; supervisor: Supervisor; engine?: EngineBridge; tools?: ToolHost };

type ServerSocketData = SocketData | EngineSocketData;

/** A request answered slower than this is logged, so a stall names its route. */
const SLOW_REQUEST_MS = 5_000;
/** How often the event-loop watch ticks, and the lag past a tick that it logs. */
const LOOP_TICK_MS = 500;
const LOOP_STALL_MS = 1_000;

/**
 * Logs every time the event loop was blocked for longer than `LOOP_STALL_MS`: every request waits on it, so a
 * synchronous job that stalls it shows up here and not as a slow route.
 */
export function watchEventLoop(log: (message: string) => void = console.warn, clock: () => number = () => performance.now()): () => void {
  let expected = clock() + LOOP_TICK_MS;
  const timer = setInterval(() => {
    const now = clock();
    const lag = now - expected;
    if (lag > LOOP_STALL_MS) log(`pi-host: event loop blocked for ${(lag / 1000).toFixed(1)} s`);
    expected = now + LOOP_TICK_MS;
  }, LOOP_TICK_MS);
  timer.unref();
  return () => clearInterval(timer);
}

/** One socket handler for the supervisor's `/ws` and the engine's `/engine/events` sockets, told apart by their data. */
function socketHandler(supervisor: Supervisor, engine: EngineBridge): WebSocketHandler<ServerSocketData> {
  const supervisorSockets = supervisor.websocket;
  const asSupervisor = (ws: ServerWebSocket<ServerSocketData>) => ws as ServerWebSocket<SocketData>;
  const asEngine = (ws: ServerWebSocket<ServerSocketData>) => ws as ServerWebSocket<EngineSocketData>;
  return {
    ...supervisorSockets,
    open: (ws) => (isEngineSocket(ws.data) ? engine.websocket.open?.(asEngine(ws)) : supervisorSockets.open?.(asSupervisor(ws))),
    message: (ws, message) => (isEngineSocket(ws.data) ? undefined : supervisorSockets.message?.(asSupervisor(ws), message)),
    close: (ws, code, reason) =>
      isEngineSocket(ws.data) ? engine.websocket.close?.(asEngine(ws), code, reason) : supervisorSockets.close?.(asSupervisor(ws), code, reason),
  };
}

/** Serve every route behind the Origin and bearer check (C3, C1). */
export function startServer({ hostname, port, tokens, supervisor, engine = createEngineBridge(), tools }: ServerOptions): Server<ServerSocketData> {
  return Bun.serve<ServerSocketData>({
    hostname,
    port,
    idleTimeout: 0,
    async fetch(request, server) {
      const url = new URL(request.url);
      const denied = authorize(request, url.pathname, tokens);
      if (denied) return denied;
      if (url.pathname === "/ws") {
        return server.upgrade(request, { data: supervisor.socketData() })
          ? undefined
          : new Response("upgrade failed", { status: 400 });
      }
      if (url.pathname === EVENTS_PATH) return engine.upgrade(request, url, server);
      if (url.pathname === "/health") return Response.json(await supervisor.health());
      const started = performance.now();
      const response =
        (await handleGateway(request, url)) ??
        (await handleMedia(request, url)) ??
        (await engine.handle(request, url)) ??
        (await tools?.handle(request, url)) ??
        (await supervisor.handle(request, url)) ??
        (await handleCatalog(request, url, supervisor, supervisor.host)) ??
        (await handleFactory(request, url)) ??
        new Response("not found", { status: 404 });
      const elapsed = performance.now() - started;
      if (elapsed > SLOW_REQUEST_MS) console.warn(`pi-host: ${request.method} ${url.pathname} took ${(elapsed / 1000).toFixed(1)} s (${response.status})`);
      return response;
    },
    websocket: socketHandler(supervisor, engine),
  });
}

if (import.meta.main) {
  const config = loadConfig();
  const tokens = { full: await loadToken(), gateway: await loadToken(config.gatewayTokenPath) };
  const engine = createEngineBridge();
  let supervisor: Supervisor;
  let tools: ToolHost;
  try {
    supervisor = await createSupervisor({ host: new LocalHost(config), resume: new ResumeState(stateDir) });
    tools = await startToolHost({ engine: engine.connection, backendToken: tokens.full });
  } catch (error) {
    console.error(`pi-host: ${error instanceof Error ? error.message : String(error)}`);
    process.exit(1);
  }
  engine.serveTools(tools.server);
  /** Stop every Pi session (each persists its session file), the omp gateway, the tool server and the engine connection, then exit. */
  async function shutdown(): Promise<never> {
    await supervisor.shutdown();
    await tools.close();
    await engine.close();
    stopOmp();
    process.exit(0);
  }
  const server = startServer({
    hostname: process.env.PI_HOST_BIND_HOST ?? "127.0.0.1",
    port: config.gatewayPort,
    tokens,
    supervisor,
    engine,
    tools,
  });
  supervisor.startSpares();
  console.log(`pi-host listening on http://${server.hostname}:${server.port}`);
  watchEventLoop();
  void supervisor.resumeInterrupted().catch((error) => console.error(`pi-host: resume failed: ${String(error)}`));
  for (const signal of ["SIGINT", "SIGTERM"] as const) process.on(signal, () => void shutdown());
}
