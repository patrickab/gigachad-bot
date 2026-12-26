/**
 * genai-host: completion gateway, usage, engine bridge and tool server for gigachad-bot.
 *
 * - Consumes: the installed `pi` binary (`GENAI_HOST_PI_BIN`, for `/health`'s version), ~/.pi/agent (auth, models),
 *   `GENAI_HOST_BIND_HOST`, `GENAI_HOST_PORT` (default: development's in `deploy/addresses.json`), the full and gateway token files (`auth.ts`)
 * - Provides: loopback only, bearer token (C1: the gateway token opens `/v1/*` only): the completion gateway `/v1/*` and
 *   `/usage` (`gateway/index.ts`, over package completion-bridge wired in `gateway/completionBridge.ts`);
 *   the engine bridge routes `/engine/*` (`engine/index.ts`, contract engine-host-api);
 *   the tool server's `PUT /tools/secret-values/*` (`tools/host.ts`, contract gigachad-tool-server); `GET /tools/running-terminal?session=`
 *   `{terminal}`, where the backend attaches the user to a thread's processes (`tools/process.ts`); `GET /health`
 *   `{ok, piVersion}` for redeploy.sh; the Memory window's `/memory/*` (`memory/routes.ts`, contract
 *   user-memory-wiring); the Findings panel's `/explorations*` (`explorations.ts`); `WS /browser/stream` (`tools/browserStream.ts`, contract session-browser) when
 *   `startServer` got browser sessions; `POST /logins/renew`, where the backend has a login of Pi renewed ahead of time;
 *   `POST /logins/claude/start` and `/finish`, where it signs in to a further Claude subscription, which it stores itself
 *
 * One Bun websocket handler serves both socket kinds; a socket's data names its kind (`engineEvents` or
 * `browserStream`) and picks the handler, also for client frames (an engine socket's resume frame).
 *
 * The tool server (`tools/host.ts`) runs on its own port for genai-host's lifetime, over the engine bridge's connection;
 * the bridge issues threads' tool grants on it and, before a thread's turn, reads the thread's record from the backend
 * to refresh its place (adopting a thread without record by its token's role). agent-factory's grants genai-host bound
 * and each thread's last applied config version are kept beside its token state, in the tool state dir of this
 * genai-host (development and production each have their own). Agent sessions run as threads in the engine, not here. Factory actions
 * run through the backend's factory CLI (`src/lib/factory_cli.py`); genai-host calls the CLI only for the grants of
 * agent-factory's tool server (`engine/factoryGrants.ts`).
 *
 * The engine behind the bridge is the Pi engine with the threads store's moved and frozen threads
 * (`engine/piThreads.ts`, contract pi-only-engine). Thread config versions live in `thread-config-versions.pi.json`
 * beside the factory grants: versions recorded while the retired engine served a thread never count as applied on Pi.
 */
import type { Server, ServerWebSocket } from "bun";
import { dirname, join } from "node:path";
import type { SessionId } from "harness-bridge";
import addresses from "../../deploy/addresses.json";
import { authorize, gatewayTokenPath, loadToken, type Tokens } from "./auth.ts";
import { callFactoryCli, createFactoryGrants, FACTORY_GRANTS_FILE } from "./engine/factoryGrants.ts";
import { CALL_PATH, createEngineBridge, EVENTS_PATH, warnWhenSlow, type EngineBridge, type EngineSocketData } from "./engine/index.ts";
import { configVersionStore } from "./engine/threadSetup.ts";
import { ClaudeLoginRefused, finishClaudeLogin, renewLogin, startClaudeLogin } from "completion-bridge/pi";
import { completionBridge } from "./gateway/completionBridge.ts";
import { handleGateway } from "./gateway/index.ts";
import { handleExplorations } from "./explorations.ts";
import { handleMemory } from "./memory/routes.ts";
import {
  BROWSER_STREAM_PATH,
  createBrowserStream,
  type BrowserStreamSessions,
  type BrowserStreamSocketData,
} from "./tools/browserStream.ts";
import { canUseUserScope, childEnv } from "./tools/childEnv.ts";
import { browserSessions } from "./tools/browserSessions.ts";
import { createBackendClient } from "./tools/backend.ts";
import { endSessionTerminals, endTerminals, runningTerminal } from "./tools/process.ts";
import { startToolHost, TOOL_SERVER_STATE_PATH, type ToolHost } from "./tools/host.ts";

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
};

type SocketData = EngineSocketData | BrowserStreamSocketData;

function isBrowserSocket(ws: ServerWebSocket<SocketData>): ws is ServerWebSocket<BrowserStreamSocketData> {
  return "browserStream" in ws.data;
}

const RUNNING_TERMINAL_PATH = "/tools/running-terminal";
const RENEW_LOGIN_PATH = "/logins/renew";
const START_CLAUDE_LOGIN_PATH = "/logins/claude/start";
const FINISH_CLAUDE_LOGIN_PATH = "/logins/claude/finish";
const DEFAULT_ADDRESS = addresses.development.genaiHost;
/** The file the Pi engine's config versions have always been kept in, apart from the retired engine's. */
const CONFIG_VERSIONS_FILE = "thread-config-versions.pi.json";
/** How often the event-loop watch ticks, and the lag past a tick that it logs. */
const LOOP_TICK_MS = 500;
const LOOP_STALL_MS = 1_000;
/** How often idle session browsers are looked for; a browser lives at most this long past its idle window. */
const BROWSER_IDLE_CHECK_INTERVAL_MS = 60_000;
/** How long a shutdown waits for browsers and terminals to end; a preview is killed 5 s after its SIGTERM. */
const UNSCOPED_END_LIMIT_MS = 3_000;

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

/** Starts a sign-in to a Claude subscription: `{url}` of the page that shows its code. */
async function startClaudeLoginRoute(): Promise<Response> {
  try {
    return Response.json({ url: await startClaudeLogin() });
  } catch {
    return Response.json({ error: "The sign-in could not be started" }, { status: 502 });
  }
}

/** Ends a started sign-in with `{code}`: `{login}`, the only answer that holds one. A refusal says why, without the provider's words. */
async function finishClaudeLoginRoute(request: Request): Promise<Response> {
  const { code } = (await request.json()) as { code: string };
  try {
    return Response.json({ login: await finishClaudeLogin(code) }, { headers: { "cache-control": "no-store" } });
  } catch (cause) {
    const error = cause instanceof ClaudeLoginRefused ? cause.message : "The sign-in failed. Open the link again for a new code";
    console.warn(`genai-host: Claude sign-in: ${error}`);
    return Response.json({ error }, { status: 502 });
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
}: ServerOptions): Server<SocketData> {
  const browser = browserSessions && createBrowserStream(browserSessions);
  return Bun.serve<SocketData>({
    hostname,
    port,
    idleTimeout: 0,
    async fetch(request, server) {
      const url = new URL(request.url);
      const denied = authorize(request, url.pathname, tokens);
      if (denied) return denied;
      if (url.pathname === EVENTS_PATH) return engine.upgrade(request, url, server);
      if (url.pathname === BROWSER_STREAM_PATH && browser) return browser.upgrade(request, url, server);
      if (url.pathname === "/health") return Response.json(health);
      if (url.pathname === RUNNING_TERMINAL_PATH) {
        return Response.json({ terminal: await runningTerminal((url.searchParams.get("session") ?? "") as SessionId) });
      }
      if (url.pathname === RENEW_LOGIN_PATH && request.method === "POST") return renewLoginRoute(request);
      if (url.pathname === START_CLAUDE_LOGIN_PATH && request.method === "POST") return startClaudeLoginRoute();
      if (url.pathname === FINISH_CLAUDE_LOGIN_PATH && request.method === "POST") return finishClaudeLoginRoute(request);
      const started = performance.now();
      const response =
        (await handleGateway(request, url)) ??
        (await engine.handle(request, url)) ??
        (await handleMemory(request, url)) ??
        (await handleExplorations(request, url)) ??
        (await tools?.handle(request, url)) ??
        new Response("not found", { status: 404 });
      // The engine bridge logs its slow calls itself, by method.
      if (url.pathname !== CALL_PATH) warnWhenSlow(`${request.method} ${url.pathname}`, started, response.status);
      return response;
    },
    websocket: {
      open(ws) {
        if (isBrowserSocket(ws)) browser?.websocket.open(ws);
        else engine.websocket.open?.(ws as ServerWebSocket<EngineSocketData>);
      },
      message(ws, message) {
        if (isBrowserSocket(ws)) browser?.websocket.message(ws, message);
        else engine.websocket.message?.(ws as ServerWebSocket<EngineSocketData>, message);
      },
      close(ws, code, reason) {
        if (isBrowserSocket(ws)) browser?.websocket.close(ws);
        else engine.websocket.close?.(ws as ServerWebSocket<EngineSocketData>, code, reason);
      },
    },
  });
}

if (import.meta.main) {
  const tokens = { full: await loadToken(), gateway: await loadToken(gatewayTokenPath) };
  const toolsStatePath = TOOL_SERVER_STATE_PATH;
  const factoryGrants = createFactoryGrants(callFactoryCli, join(dirname(toolsStatePath), FACTORY_GRANTS_FILE));
  const configVersions = configVersionStore(join(dirname(toolsStatePath), CONFIG_VERSIONS_FILE));
  const engine = createEngineBridge({ factoryGrants, configVersions });
  let health: Health;
  let tools: ToolHost;
  try {
    health = { ok: true, piVersion: await piVersion(process.env.GENAI_HOST_PI_BIN || "pi") };
    tools = await startToolHost({ engine: engine.connection, backendToken: tokens.full, statePath: toolsStatePath });
  } catch (error) {
    console.error(`genai-host: ${error instanceof Error ? error.message : String(error)}`);
    process.exit(1);
  }
  engine.serveTools(tools.server, { tokenStatePath: tools.statePath, records: createBackendClient(tokens.full) });
  setInterval(() => {
    browserSessions.releaseIdle().catch((error) => {
      console.error(`genai-host: releasing idle browsers failed: ${String(error)}`);
    });
  }, BROWSER_IDLE_CHECK_INTERVAL_MS);
  engine.onSessionDeleted((session) => {
    browserSessions.close(session).catch((error) => {
      console.error(`genai-host: closing the browser of deleted thread ${session} failed: ${String(error)}`);
    });
    endSessionTerminals(session).catch((error) => {
      console.error(`genai-host: ending the terminals of deleted thread ${session} failed: ${String(error)}`);
    });
  });
  /**
   * Stop the tool server, the engine connection and what the completion bridge started, then exit. Browsers and terminals
   * live on in their systemd scopes; without scopes (a preview) nobody would end them, so they go first.
   */
  async function shutdown(): Promise<never> {
    if (!canUseUserScope()) {
      await Promise.race([Promise.allSettled([browserSessions.releaseAll(), endTerminals()]), Bun.sleep(UNSCOPED_END_LIMIT_MS)]);
    }
    await tools.close();
    await engine.close();
    completionBridge.close();
    process.exit(0);
  }
  const server = startServer({
    hostname: process.env.GENAI_HOST_BIND_HOST ?? DEFAULT_ADDRESS.host,
    port: Number(process.env.GENAI_HOST_PORT || DEFAULT_ADDRESS.port),
    tokens,
    health,
    engine,
    tools,
    browserSessions,
  });
  console.log(`genai-host listening on http://${server.hostname}:${server.port}`);
  watchEventLoop();
  for (const signal of ["SIGINT", "SIGTERM"] as const) process.on(signal, () => void shutdown());
}
