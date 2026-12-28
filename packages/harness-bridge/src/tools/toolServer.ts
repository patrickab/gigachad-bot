// The tool server: one loopback HTTP server that is the MCP server of every thread and streams wakes and pool messages
// to clients the engine does not run. A request without a valid bearer token answers 401.
import { EngineError, type Capability, type Engine, type McpServer, type Notice, type SessionId } from "../contract";
import { sessionDeliveryOf } from "../messagePools/sessionDelivery";
import { CallOrders } from "./callOrder";
import { handleMcpRequest, RunningCalls, type McpServerSide } from "./mcp";
import { SessionEvents } from "./sessionEvents";
import { TokenStore, type ResolvedToken } from "./tokenStore";
import type { RunningToolServer, ThreadItemPart, ToolGrant, ToolServerOptions, WakeContext } from "./types";

const LOOPBACK_HOST = "127.0.0.1";
const MAX_WAKE_LINE_LENGTH = 500;
const DEFAULT_PROGRESS_INTERVAL_MS = 15_000;
const SESSION_HEADER = "Harness-Bridge-Session";
const EVENT_STREAM_PATH = /^\/sessions\/([^/]+)\/events$/;
const CONFIRM_PATH = /^\/sessions\/([^/]+)\/messages\/([^/]+)\/confirm$/;

export async function createToolServer(options: ToolServerOptions): Promise<RunningToolServer> {
  assertValidOptions(options);
  const tokens = await TokenStore.open(options.fixedTokens ?? [], options.statePath);
  const sessionEvents = new SessionEvents();
  const delivery = options.messagePools && sessionDeliveryOf(options.messagePools);
  const closing = new AbortController();
  const toolNames = new Set(options.tools.map((tool) => tool.name));
  const origin = { kind: "toolServer", server: options.name } as const;

  async function wake(session: SessionId, wake: string | WakeContext): Promise<void> {
    const { text, summary, react, key }: WakeContext = typeof wake === "string" ? { text: wake, summary: wake, react: true } : wake;
    assertValidWakeLine(summary);
    // Only an injection honours the key: an event line or a steer would tell a repeat twice, or lose the text.
    const mustInject = key !== undefined;
    if (!mustInject && !tokens.hasBoundToken(session)) {
      sessionEvents.append(session, { event: "wake", data: { line: summary } });
      return;
    }
    const engineSession = (await options.engineSessionOf?.(session)) ?? session;
    const capabilities = await capabilitiesOf(options.engine, engineSession);
    if (mustInject || capabilities.has("injectContext")) {
      // Without `idleContext` an idle session refuses context that asks for no reaction.
      const mustReact = react || !capabilities.has("idleContext");
      await options.engine.injectContext(engineSession, { text, summary, outcome: "info", source: origin, react: mustReact, key });
      return;
    }
    await options.engine.send(engineSession, { message: [{ type: "text", text }], delivery: "steer" });
  }

  function handOverThreadItem(session: SessionId, item: ThreadItemPart["item"]): void {
    options.onThreadItem?.({ session, at: new Date().toISOString(), item });
  }

  function status(session: SessionId, key: string, text: string | null): void {
    if (key === "") throw new EngineError("invalid_input", "A status line needs a non-empty key");
    handOverThreadItem(session, { type: "status", origin, key, text });
  }

  function notice(session: SessionId, notice: Omit<Notice, "origin">): void {
    handOverThreadItem(session, { type: "notice", ...notice, origin });
  }

  const callOrders = options.tools.some((tool) => tool.inOrder) ? new CallOrders() : undefined;

  const mcpServerSide: McpServerSide = {
    name: options.name,
    tools: options.tools,
    progressIntervalMs: options.progressIntervalMs ?? DEFAULT_PROGRESS_INTERVAL_MS,
    runningCalls: new RunningCalls(),
    callOrders,
  };

  async function handle(request: Request): Promise<Response> {
    const bearer = bearerOf(request);
    const token = bearer === undefined ? undefined : tokens.resolve(bearer);
    if (bearer === undefined || token === undefined) return new Response("Unauthorized", { status: 401 });
    const { pathname } = new URL(request.url);
    if (pathname === "/mcp") return handleMcp(request, token, bearer);
    const eventStreamSession = EVENT_STREAM_PATH.exec(pathname)?.[1];
    if (eventStreamSession !== undefined) {
      return handleEventStream(request, token, decodeURIComponent(eventStreamSession) as SessionId);
    }
    const [, confirmingSession, messageId] = CONFIRM_PATH.exec(pathname) ?? [];
    if (confirmingSession !== undefined && messageId !== undefined) {
      const session = decodeURIComponent(confirmingSession) as SessionId;
      return handleConfirmation(request, token, session, decodeURIComponent(messageId));
    }
    return new Response("Not found", { status: 404 });
  }

  function handleMcp(request: Request, token: ResolvedToken, bearer: string): Promise<Response> | Response {
    if (request.method !== "POST") return new Response("Method not allowed", { status: 405 });
    const caller = {
      token,
      bearer,
      sessionHeader: request.headers.get(SESSION_HEADER),
      signal: AbortSignal.any([request.signal, closing.signal]),
    };
    return handleMcpRequest(request, caller, mcpServerSide);
  }

  function handleEventStream(request: Request, token: ResolvedToken, session: SessionId): Response {
    if (token.kind !== "fixed") return new Response("Unauthorized", { status: 401 });
    if (request.method !== "GET") return new Response("Method not allowed", { status: 405 });
    const stream = sessionEvents.open(session, request.headers.get("Last-Event-ID"));
    if (stream === undefined) return new Response("Cursor cannot be resumed", { status: 410 });
    delivery?.streamOpened(session);
    return new Response(stream, {
      headers: { "Content-Type": "text/event-stream", "Cache-Control": "no-cache" },
    });
  }

  function handleConfirmation(request: Request, token: ResolvedToken, session: SessionId, messageId: string): Response {
    if (token.kind !== "fixed") return new Response("Unauthorized", { status: 401 });
    if (request.method !== "POST") return new Response("Method not allowed", { status: 405 });
    if (delivery === undefined) return new Response("Not found", { status: 404 });
    try {
      if (delivery.confirm(session, messageId) === "unknown") return new Response("No such message", { status: 404 });
    } catch (error) {
      console.error(`Tool server ${options.name}: message ${messageId} of ${session} is not recorded:`, error);
      return new Response("Not recorded", { status: 500 });
    }
    return new Response(null, { status: 204 });
  }

  // No idle timeout: a tool call may block as long as its tool waits.
  const httpServer = Bun.serve({ hostname: LOOPBACK_HOST, port: options.port ?? 0, idleTimeout: 0, fetch: handle });
  const url = `http://${LOOPBACK_HOST}:${httpServer.port}`;
  let closed: Promise<void> | undefined;
  try {
    delivery?.start({
      serverName: options.name,
      isEngineSession: (session) => tokens.hasBoundToken(session),
      offer: (session, message) => sessionEvents.offer(session, message),
    });
  } catch (error) {
    // The caller gets no handle to close the server with
    await httpServer.stop(true);
    throw error;
  }

  function mcpServerOf(token: string): McpServer {
    return { name: options.name, url: `${url}/mcp`, headers: { Authorization: `Bearer ${token}` } };
  }

  return {
    name: options.name,
    url,
    toolNames: [...toolNames],
    issue(grant): ToolGrant {
      const unknownTools = grant.tools.filter((tool) => !toolNames.has(tool));
      if (unknownTools.length > 0) {
        throw new EngineError("invalid_input", `Tool server ${options.name} has no tool ${unknownTools.join(", ")}`);
      }
      const token = tokens.issue(grant);
      return {
        mcpServer: mcpServerOf(token),
        bind: (session) => tokens.bind(token, session),
        revoke: () => {
          callOrders?.revoke(token);
          return tokens.revokeToken(token);
        },
      };
    },
    latestGrant(session) {
      const bound = tokens.latestBound(session);
      return bound && { role: bound.role, tools: bound.tools, mcpServer: mcpServerOf(bound.token) };
    },
    revoke: async (session) => {
      for (const token of await tokens.revokeSession(session)) callOrders?.revoke(token);
    },
    wake,
    status,
    notice,
    close() {
      closed ??= (async () => {
        delivery?.stop();
        closing.abort();
        sessionEvents.close();
        await httpServer.stop(true);
        await tokens.flush();
      })();
      return closed;
    },
  };
}

function assertValidOptions({ name, tools, fixedTokens = [] }: ToolServerOptions): void {
  const toolNames = tools.map((tool) => tool.name);
  const duplicateTool = toolNames.find((toolName, index) => toolNames.indexOf(toolName) !== index);
  if (duplicateTool !== undefined) {
    throw new EngineError("invalid_input", `Tool server ${name} has two tools named ${duplicateTool}`);
  }
  const fixedTokenValues = fixedTokens.map((fixed) => fixed.token);
  const hasDuplicateFixedToken = new Set(fixedTokenValues).size !== fixedTokenValues.length;
  if (hasDuplicateFixedToken) throw new EngineError("invalid_input", `Tool server ${name} has two equal fixed tokens`);
  for (const fixed of fixedTokens) {
    const unknownTool = fixed.tools.find((tool) => !toolNames.includes(tool));
    if (unknownTool !== undefined) {
      throw new EngineError("invalid_input", `A fixed token of tool server ${name} names unknown tool ${unknownTool}`);
    }
  }
}

/** Of the harness that runs `session`; none when the engine does not list it. */
async function capabilitiesOf(engine: Pick<Engine, "getSession" | "harnesses">, session: SessionId): Promise<ReadonlySet<Capability>> {
  const { harness } = await engine.getSession(session);
  const harnesses = await engine.harnesses();
  return harnesses.find((listed) => listed.id === harness)?.capabilities ?? new Set();
}

function assertValidWakeLine(line: string): void {
  const length = [...line].length;
  const isOneLine = !/[\r\n]/.test(line);
  if (isOneLine && length >= 1 && length <= MAX_WAKE_LINE_LENGTH) return;
  throw new EngineError("invalid_input", `A wake line is one line of 1 to ${MAX_WAKE_LINE_LENGTH} characters`);
}

function bearerOf(request: Request): string | undefined {
  return request.headers.get("Authorization")?.match(/^Bearer (\S+)$/)?.[1];
}
