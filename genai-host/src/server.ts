/**
 * genai-host's entry: one loopback server for models, agent threads, tools, logins, memory, notes and the store. Every
 * request needs a bearer token and none may come from a browser page.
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
import { runningTerminal } from "./tools/process.ts";
import { startToolHost, TOOL_SERVER_STATE_PATH, type ToolHost } from "./tools/host.ts";
import { TOOL_FACTORIES } from "./tools/index.ts";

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
const CONFIG_VERSIONS_FILE = "thread-config-versions.pi.json";
const LOOP_TICK_MS = 500;
const LOOP_STALL_MS = 1_000;

/** Logs each time a synchronous job blocked the event loop for longer than `LOOP_STALL_MS`; answers how to stop. */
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

export async function piVersion(piBin: string): Promise<string> {
  const child = Bun.spawn([piBin, "--version"], { env: childEnv([]), stdout: "pipe", stderr: "pipe" });
  const [output, code] = await Promise.all([new Response(child.stdout).text(), child.exited]);
  if (code !== 0) throw new Error(`${piBin} --version exited ${code}: "${output.trim()}"`);
  return output.trim().split(/\s+/).pop() ?? "";
}

/** Renews one of Pi's logins. The answer never holds the login, nor the provider's words. */
async function renewLoginRoute(request: Request): Promise<Response> {
  const { provider, minValidityMs } = (await request.json()) as { provider: string; minValidityMs: number };
  try {
    await renewLogin(provider, minValidityMs);
    return Response.json({ ok: true });
  } catch {
    return Response.json({ error: `The login for ${provider} could not be renewed` }, { status: 502 });
  }
}

/** Has the backend keep the login of a further Claude subscription; rejects with `SignInRefused` and its reason when it refuses. */
export async function storeClaudeAccount(requestBackend: BackendRequest, login: OAuthCredential): Promise<void> {
  try {
    await requestBackend("POST", "/claude-accounts", { body: { login } });
  } catch (error) {
    if (!(error instanceof BackendError)) throw error;
    throw new SignInRefused(error.detail);
  }
}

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
      factories: TOOL_FACTORIES,
      statePath: toolsStatePath,
    });
  } catch (error) {
    console.error(`genai-host: ${error instanceof Error ? error.message : String(error)}`);
    process.exit(1);
  }
  const requestBackend = createBackendRequest(tokens.full);
  engine.serveTools(tools, { records: backendThreadRecords(requestBackend) });
  async function shutdown(): Promise<never> {
    // First: work the tools end or save still needs the engine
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
