/**
 * genai-host: completion gateway, usage, engine bridge and tool server for gigachad-bot.
 *
 * - Consumes: the installed `pi` binary (`GENAI_HOST_PI_BIN`, for `/health`'s version), ~/.pi/agent (auth, models),
 *   `GENAI_HOST_BIND_HOST`, `GENAI_HOST_PORT` (default: development's in `deploy/addresses.json`), the full and gateway token files (`auth.ts`)
 * - Provides: loopback only, bearer token (C1: the gateway token opens `/v1/*` only): the completion gateway `/v1/*` and
 *   `/usage` (`gateway/index.ts`, over package completion-bridge wired in `gateway/completionBridge.ts`);
 *   the engine bridge routes `/engine/*` (`engine/index.ts`, contract engine-host-api);
 *   the tool server's `PUT /tools/secret-values/*` and `POST /tools/chat`, the chats' tools (`tools/host.ts`, contract gigachad-tool-server); `GET /tools/running-terminal?session=`
 *   `{terminal}`, where the backend attaches the user to a thread's processes (`tools/process.ts`); `GET /health`
 *   `{ok, piVersion}` for redeploy.sh; the Memory window's `/memory/*` (`memory/routes.ts`, contract
 *   user-memory-wiring); the zettelkasten's `/zettelkasten/*` (`zettelkasten/routes.ts`); `POST /cheap/answers`, the cheap model's hand-over of a contract (`gateway/cheapModel.ts`); the Findings panel's `/explorations*` (`explorations.ts`); `WS /browser/stream` (`tools/browserStream.ts`, contract session-browser) when
 *   `startServer` got browser sessions; `POST /logins/renew`, where the backend has a login of Pi renewed ahead of time;
 *   the sign-in and sign-out of every login kind, `/logins` and below (`logins.ts`, contract sign-in), among them `claude`,
 *   whose login the backend's `POST /api/internal/tools/claude-accounts` stores (contract claude-account), and
 *   `connector`, the library's connectors, whose layer kind the engine bridge gives to agents (contract connectors);
 *   the store of agents, skills and connectors, `/library/*` (`library.ts`, contract library-http)
 *
 * Perf records (contract perf-records): the process entry starts the recording, which takes `GIGACHAD_PERF_INSTANCE` out
 * of the environment, and hands it to the engine bridge for an engine of its own. Every request runs under the trace of its
 * `X-Trace-Id`, so engine calls are recorded with it and the calls to the Pi service carry it on. Trap: `Bun.spawn` without
 * `env` still passes the removed variable on, so a child that could record needs `env: process.env`.
 *
 * One Bun websocket handler serves both socket kinds; a socket's data names its kind (`engineEvents` or
 * `browserStream`) and picks the handler, also for client frames (an engine socket's resume frame).
 *
 * The tool server (`tools/host.ts`) runs on its own port for genai-host's lifetime, over the engine bridge's connection, and
 * owns the life of the sessions' browsers, terminals and messages to each other: it is told here of each deleted session;
 * the bridge issues threads' tool grants on it and, before a thread's turn, reads the thread's record from the backend
 * to refresh its place (adopting a thread without record by its bound grant's role). agent-factory's grants genai-host bound
 * and each thread's last applied config version are kept beside its token state, in the tool state dir of this
 * genai-host (development and production each have their own). Agent sessions run as threads in the engine, not here. Factory actions
 * run through the backend's factory CLI (`src/lib/factory_client/factory_cli.py`); genai-host calls the CLI itself (`factoryCli.ts`)
 * only for the grants of agent-factory's tool server (`engine/factoryGrants.ts`) and to wake the finding explainer or
 * request its clean-up (`explainers.ts`).
 *
 * The engine behind the bridge is the Pi engine with the threads store's moved and frozen threads
 * (`engine/piThreads.ts`, contract pi-only-engine). Thread config versions live in `thread-config-versions.pi.json`
 * beside the factory grants: versions recorded while the retired engine served a thread never count as applied on Pi.
 */
import type { Server, ServerWebSocket } from "bun";
import { dirname, join } from "node:path";
import type { OAuthCredential } from "@earendil-works/pi-ai";
import { openCatalogues } from "agent-catalogues";
import { connectorKinds, ownAgentSource, SignInRefused, type SessionId } from "harness-bridge";
import { claudeAccountLogin, piConnectorLogins, providerLogins } from "harness-bridge/pi";
import { runWithTrace, startRecording, watchEventLoop as recordEventLoopLag } from "perf";
import type { Answer } from "./answer-schemas.ts";
import { authorize, gatewayTokenPath, loadToken, type Tokens } from "./auth.ts";
import { library } from "./engine/agents.ts";
import { callFactoryCli, createFactoryGrants, FACTORY_GRANTS_FILE } from "./engine/factoryGrants.ts";
import { CALL_PATH, createEngineBridge, EVENTS_PATH, listenAddress, warnWhenSlow, type EngineBridge, type EngineSocketData } from "./engine/index.ts";
import { backendThreadRecords, configVersionStore } from "./engine/threadSetup.ts";
import { renewLogin } from "completion-bridge/pi";
import { completionBridge } from "./gateway/completionBridge.ts";
import { handleGateway } from "./gateway/index.ts";
import { handleExplorations } from "./explorations.ts";
import { createLibraryRoutes, type LibraryRoutes } from "./library.ts";
import { createLogins, type Logins } from "./logins.ts";
import { handleMemory } from "./memory/routes.ts";
import { handleCheapAnswer } from "./gateway/cheapModel.ts";
import { handleZettelkasten } from "./zettelkasten/routes.ts";
import {
  BROWSER_STREAM_PATH,
  createBrowserStream,
  type BrowserStreamSessions,
  type BrowserStreamSocketData,
} from "./tools/browserStream.ts";
import { childEnv } from "./tools/childEnv.ts";
import { browserSessions } from "./tools/browserSessions.ts";
import { BackendError, createBackendRequest, type BackendRequest } from "./tools/backend.ts";
import { endSessionTerminals, endTerminals, runningTerminal } from "./tools/process.ts";
import { startToolHost, TOOL_SERVER_STATE_PATH, type ToolHost } from "./tools/host.ts";
import { reportLostNotes } from "./tools/zettelkasten.ts";

/** What `GET /health` answers: redeploy.sh compares `piVersion` with the installed Pi. */
export type Health = { ok: true; piVersion: string };

export type ServerOptions = {
  hostname: string;
  port: number;
  tokens: Tokens;
  health: Health;
  engine?: EngineBridge;
  tools?: ToolHost;
  /** Serves `WS /browser/stream`; without it that path answers 404. */
  browserSessions?: BrowserStreamSessions;
  /** Serves `/logins` and the sign-in below it; without it those paths answer 404. */
  logins?: Logins;
  /** Serves `/library/*`; without it those paths answer 404. */
  libraryRoutes?: LibraryRoutes;
};

type SocketData = EngineSocketData | BrowserStreamSocketData;

function isBrowserSocket(ws: ServerWebSocket<SocketData>): ws is ServerWebSocket<BrowserStreamSocketData> {
  return "browserStream" in ws.data;
}

const RUNNING_TERMINAL_PATH = "/tools/running-terminal";
const RENEW_LOGIN_PATH = "/logins/renew";
/** The file the Pi engine's config versions have always been kept in, apart from the retired engine's. */
const CONFIG_VERSIONS_FILE = "thread-config-versions.pi.json";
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
    if (lag > LOOP_STALL_MS) log(`genai-host: event loop blocked for ${(lag / 1000).toFixed(1)} s`);
    expected = now + LOOP_TICK_MS;
  }, LOOP_TICK_MS);
  timer.unref();
  return () => clearInterval(timer);
}

/** The version `piBin --version` reports (its last word). */
export async function piVersion(piBin: string): Promise<string> {
  const child = Bun.spawn([piBin, "--version"], { env: childEnv([]), stdout: "pipe", stderr: "pipe" });
  const [output, code] = await Promise.all([new Response(child.stdout).text(), child.exited]);
  if (code !== 0) throw new Error(`${piBin} --version exited ${code}: "${output.trim()}"`);
  return output.trim().split(/\s+/).pop() ?? "";
}

/** Renews one of Pi's logins (`{provider, minValidityMs}`). The answer never holds the login, nor the provider's words. */
async function renewLoginRoute(request: Request): Promise<Response> {
  const { provider, minValidityMs } = (await request.json()) as { provider: string; minValidityMs: number };
  try {
    await renewLogin(provider, minValidityMs);
    return Response.json({ ok: true });
  } catch {
    return Response.json({ error: `The login for ${provider} could not be renewed` }, { status: 502 });
  }
}

/** Has the backend keep the login of a further Claude subscription; its refusal becomes the sign-in's. */
export async function storeClaudeAccount(requestBackend: BackendRequest, login: OAuthCredential): Promise<void> {
  try {
    await requestBackend("POST", "/claude-accounts", { body: { login } });
  } catch (error) {
    if (!(error instanceof BackendError)) throw error;
    // The backend's `detail`, without the route `BackendError` names before it
    throw new SignInRefused(error.message.replace(/^backend POST \S+: /, ""));
  }
}

/** Serve every route behind the Origin and bearer check (C3, C1). */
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
}: ServerOptions): Server<SocketData> {
  const browser = browserSessions && createBrowserStream(browserSessions);
  async function respond(request: Request, server: Server<SocketData>): Promise<Response | undefined> {
    const url = new URL(request.url);
    const denied = authorize(request, url.pathname, tokens);
    if (denied) return denied;
    if (url.pathname === EVENTS_PATH) return engine.upgrade(request, url, server);
    if (url.pathname === BROWSER_STREAM_PATH && browser) return browser.upgrade(request, url, server);
    if (url.pathname === "/health") return Response.json(health);
    if (url.pathname === RUNNING_TERMINAL_PATH) {
      const terminal = await runningTerminal((url.searchParams.get("session") ?? "") as SessionId);
      return Response.json({ terminal } satisfies Answer<"RunningTerminalAnswer">);
    }
    if (url.pathname === RENEW_LOGIN_PATH && request.method === "POST") return renewLoginRoute(request);
    const started = performance.now();
    const response =
      (await handleGateway(request, url)) ??
      (await engine.handle(request, url)) ??
      (await handleMemory(request, url)) ??
      (await handleZettelkasten(request, url)) ??
      (await handleCheapAnswer(request, url)) ??
      (await handleExplorations(request, url)) ??
      (await logins?.handle(request, url)) ??
      (await libraryRoutes?.handle(request, url)) ??
      (await tools?.handle(request, url)) ??
      new Response("not found", { status: 404 });
    // The engine bridge logs its slow calls itself, by method.
    if (url.pathname !== CALL_PATH) warnWhenSlow(`${request.method} ${url.pathname}`, started, response.status);
    return response;
  }

  return Bun.serve<SocketData>({
    hostname,
    port,
    idleTimeout: 0,
    fetch: (request, server) => runWithTrace(request.headers.get("x-trace-id") ?? undefined, () => respond(request, server)),
    websocket: {
      open(ws) {
        if (isBrowserSocket(ws)) browser?.websocket.open(ws);
        else engine.websocket.open?.(ws as ServerWebSocket<EngineSocketData>);
      },
      message(ws, message) {
        if (isBrowserSocket(ws)) browser?.websocket.message(ws, message);
        else engine.websocket.message?.(ws as ServerWebSocket<EngineSocketData>, message);
      },
      drain(ws) {
        if (!isBrowserSocket(ws)) engine.websocket.drain?.(ws as ServerWebSocket<EngineSocketData>);
      },
      close(ws, code, reason) {
        if (isBrowserSocket(ws)) browser?.websocket.close(ws);
        else engine.websocket.close?.(ws as ServerWebSocket<EngineSocketData>, code, reason);
      },
    },
  });
}

if (import.meta.main) {
  // Read before the start, which removes it: an engine of this genai-host's own records as the same instance
  const perfInstance = process.env.GIGACHAD_PERF_INSTANCE;
  startRecording("genai-host");
  recordEventLoopLag("genai-host");
  const tokens = { full: await loadToken(), gateway: await loadToken(gatewayTokenPath) };
  const toolsStatePath = TOOL_SERVER_STATE_PATH;
  const factoryGrants = createFactoryGrants(callFactoryCli, join(dirname(toolsStatePath), FACTORY_GRANTS_FILE));
  const configVersions = configVersionStore(join(dirname(toolsStatePath), CONFIG_VERSIONS_FILE));
  // One call: the agents' layer and the logins share what they learn about servers that need no login
  const connectors = connectorKinds({ sources: [library], logins: piConnectorLogins() });
  const engine = createEngineBridge({ factoryGrants, configVersions, connectorLayer: connectors.layerKind, perfInstance });
  let health: Health;
  let tools: ToolHost;
  try {
    health = { ok: true, piVersion: await piVersion(process.env.GENAI_HOST_PI_BIN || "pi") };
    tools = await startToolHost({
      engine: engine.connection,
      backendToken: tokens.full,
      statePath: toolsStatePath,
      browsers: browserSessions,
      terminals: { endSession: endSessionTerminals, endAll: () => endTerminals() },
    });
  } catch (error) {
    console.error(`genai-host: ${error instanceof Error ? error.message : String(error)}`);
    process.exit(1);
  }
  const requestBackend = createBackendRequest(tokens.full);
  engine.serveTools(tools.server, { records: backendThreadRecords(requestBackend) });
  engine.onSessionDeleted(tools.sessionDeleted);
  reportLostNotes().catch((error) => console.error("genai-host: reporting lost zettelkasten notes failed:", error));
  /** Stop the tool server, the engine connection and what the completion bridge started, then exit. */
  async function shutdown(): Promise<never> {
    await tools.close();
    await engine.close();
    completionBridge.close();
    process.exit(0);
  }
  const server = startServer({
    ...listenAddress(),
    tokens,
    health,
    engine,
    tools,
    browserSessions,
    logins: createLogins([
      providerLogins(),
      claudeAccountLogin((login) => storeClaudeAccount(requestBackend, login)),
      connectors.loginKind,
    ]),
    libraryRoutes: createLibraryRoutes({ library, catalogues: openCatalogues(), ownAgents: ownAgentSource() }),
  });
  console.log(`genai-host listening on http://${server.hostname}:${server.port}`);
  watchEventLoop();
  for (const signal of ["SIGINT", "SIGTERM"] as const) process.on(signal, () => void shutdown());
}
