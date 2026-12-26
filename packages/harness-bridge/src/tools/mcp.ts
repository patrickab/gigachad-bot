// The MCP side of the tool server (contract `tool-server`, "/mcp"), on the official `@modelcontextprotocol/sdk`:
// one stateless SDK server and Streamable HTTP transport per HTTP request, answering one already authenticated
// caller. The HTTP layer (./toolServer.ts) authenticates, routes and owns everything beyond one request.
// - Stateless: no `Mcp-Session-Id`, so a thread's client goes on calling after a consumer restart
// - A tool runs only when the caller's token names it and the server has it; otherwise -32602 and nothing runs
// - A fixed token's session comes from the call's `_meta`, else the connection's `Harness-Bridge-Session` header
// - A result's `uiOnly` never reaches the MCP result: it goes to `onUiOnly` (see ./toolServer.ts)
// - Answers are event streams: while a tool runs, a caller that sent a progress token gets a progress notification every
//   `progressIntervalMs`. Clients end a silent request (Pi after 60 s) and restart that clock on progress, so a tool may
//   take as long as it needs, while a server that died still times out
// - Calls of tools marked `inOrder` wait for their turn (./callOrder.ts), reporting progress like running ones
// - `notifications/cancelled` (Pi's Stop) arrives as a request of its own, so the running calls are kept across requests
//   (`RunningCalls`): it aborts the `signal` of the call with that request id, of the same token and session only.
//   Clients count their ids anew, so two processes of one session can use the same id at once: then neither is aborted
// - A tool's context reaches the server's `wake`, `status` and `notice` for the call's session, also after it returned
// Only modules under src/tools/ may import the SDK, so the other entries never load it.
import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { WebStandardStreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/webStandardStreamableHttp.js";
import {
  CallToolRequestSchema,
  CancelledNotificationSchema,
  ErrorCode,
  ListToolsRequestSchema,
  McpError,
  type CallToolResult,
  type RequestId,
} from "@modelcontextprotocol/sdk/types.js";
import type { Json, Notice, SessionId } from "../contract";
import type { CallOrders, ClientMessage, Turn } from "./callOrder";
import type { ResolvedToken } from "./tokenStore";
import type { Tool, ToolContext, ToolResult } from "./types";

const SESSION_META_KEY = "harness-bridge/session";
/** Claude Code's own id of the tool call; not verified against a real client. */
const TOOL_CALL_ID_META_KEY = "claudecode/toolUseId";
const SERVER_VERSION = "1.0.0";

export type McpCaller = {
  token: ResolvedToken;
  /** The bearer token itself: tells the calls of two tokens apart. */
  bearer: string;
  /** The `Harness-Bridge-Session` header of the request, when set. */
  sessionHeader: string | null;
  signal: AbortSignal;
};

export type FinishedCall = {
  tool: string;
  session: SessionId;
  role: string;
  toolCallId: string | undefined;
  result: ToolResult;
};

export type McpServerSide = {
  name: string;
  tools: readonly Tool[];
  wake(session: SessionId, line: string): Promise<void>;
  status(session: SessionId, key: string, text: string | null): void;
  notice(session: SessionId, notice: Omit<Notice, "origin">): void;
  /** Called once per tool that returned a result, before the result is answered. */
  onCallFinished(call: FinishedCall): void;
  progressIntervalMs: number;
  runningCalls: RunningCalls;
  /** Set on a server with a tool marked `inOrder`. */
  callOrders?: CallOrders;
};

/** The tool calls running on one tool server, by who may cancel them: token, session and JSON-RPC request id. */
export class RunningCalls {
  private readonly cancellations = new Map<string, Set<AbortController>>();

  /** Runs `call` with a signal that aborts when `cancel` names it or `callerSignal` aborts. */
  async run<Result>(key: string, callerSignal: AbortSignal, call: (signal: AbortSignal) => Promise<Result>): Promise<Result> {
    const cancellation = new AbortController();
    const calls = this.cancellations.get(key) ?? new Set();
    this.cancellations.set(key, calls.add(cancellation));
    const forget = () => {
      calls.delete(cancellation);
      if (calls.size === 0 && this.cancellations.get(key) === calls) this.cancellations.delete(key);
    };
    // A caller that left cancels nothing any more, and must not make the id of a live call ambiguous
    callerSignal.addEventListener("abort", forget, { once: true });
    try {
      return await call(AbortSignal.any([callerSignal, cancellation.signal]));
    } finally {
      callerSignal.removeEventListener("abort", forget);
      forget();
    }
  }

  cancel(key: string): void {
    const calls = this.cancellations.get(key);
    if (calls?.size !== 1) return;
    for (const cancellation of calls) cancellation.abort();
  }
}

function callKey(caller: McpCaller, session: SessionId, request: RequestId): string {
  return JSON.stringify([caller.bearer, session, request]);
}

type JsonObject = { [key: string]: Json };

/** Answers one `/mcp` request of an authenticated caller. */
export async function handleMcpRequest(request: Request, caller: McpCaller, side: McpServerSide): Promise<Response> {
  const turn = side.callOrders && (await receiveForOrder(request, caller, side, side.callOrders));
  const server = createMcpServer(caller, side, turn);
  const transport = new WebStandardStreamableHTTPServerTransport();
  await server.connect(transport);
  // Not closed here: the call still runs when the response starts. The transport ends the stream with the answer, and
  // `caller.signal` aborts the call when the client leaves
  const response = await transport.handleRequest(request);
  if (!response.ok) turn?.end();
  return response;
}

/** Counts the request's messages as arrived; the call of a marked tool gets its turn. A batch's calls are not ordered. */
async function receiveForOrder(request: Request, caller: McpCaller, side: McpServerSide, orders: CallOrders): Promise<Turn | undefined> {
  // What is no JSON is left to the transport to refuse.
  const body: unknown = await request.clone().json().catch(() => undefined);
  const messages = (Array.isArray(body) ? body : [body]).filter((message) => typeof message === "object" && message !== null);
  const turns = messages.map((message: ClientMessage) => {
    // Only a call the SDK accepts reaches the handler that ends its turn
    const call = CallToolRequestSchema.safeParse(message);
    const isMarkedCall =
      !Array.isArray(body) && call.success && grantedTools(caller, side).some((tool) => tool.name === call.data.params.name && tool.inOrder);
    const meta = (message.params as { _meta?: { [key: string]: unknown } } | undefined)?._meta;
    const session = knownSession(meta, caller);
    // A call naming no session is refused before it would end its turn, so it gets none.
    return orders.receive(caller.bearer, session ?? ("" as SessionId), message, isMarkedCall && session !== undefined);
  });
  return turns.find((turn) => turn !== undefined);
}

function grantedTools(caller: McpCaller, side: McpServerSide): Tool[] {
  return side.tools.filter((tool) => caller.token.tools.includes(tool.name));
}

function createMcpServer(caller: McpCaller, side: McpServerSide, turn: Turn | undefined): Server {
  const server = new Server({ name: side.name, version: SERVER_VERSION }, { capabilities: { tools: {} } });
  const granted = grantedTools(caller, side);

  server.setRequestHandler(ListToolsRequestSchema, () => ({
    tools: granted.map((tool) => {
      const { description, inputSchema } = tool.listingFor?.(caller.token.role) ?? tool;
      return { name: tool.name, description, inputSchema: inputSchema as { type: "object" } };
    }),
  }));

  server.setRequestHandler(CallToolRequestSchema, async (request, extra): Promise<CallToolResult> => {
    const { name, _meta: meta } = request.params;
    const tool = granted.find((candidate) => candidate.name === name);
    if (tool === undefined) throw new McpError(ErrorCode.InvalidParams, `Tool ${name} is not available to this caller`);
    const session = callerSession(meta, caller);
    const context: Omit<ToolContext, "signal"> = {
      session,
      role: caller.token.role,
      wake: (line) => side.wake(session, line),
      status: (key, text) => side.status(session, key, text),
      notice: (notice) => side.notice(session, notice),
    };
    const progressToken = meta?.progressToken;
    let progress = 0;
    const reportProgress = () => {
      if (progressToken === undefined) return;
      progress += 1;
      // The empty message keeps clients from showing a bare counter as the tool's output. A client that left misses it
      extra.sendNotification({ method: "notifications/progress", params: { progressToken, progress, message: "" } }).catch(() => {});
    };
    const progressTimer = setInterval(reportProgress, side.progressIntervalMs);
    const input = (request.params.arguments ?? {}) as JsonObject;
    const callerSignal = AbortSignal.any([caller.signal, extra.signal]);
    const runInTurn = async (signal: AbortSignal): Promise<ToolResult> => {
      try {
        if (turn && !(await turn.start(signal))) return { text: `${name}: cancelled before its turn`, isError: true };
        return await runTool(tool, input, { ...context, signal });
      } finally {
        turn?.end();
      }
    };
    const result = await side.runningCalls
      .run(callKey(caller, session, extra.requestId), callerSignal, runInTurn)
      .finally(() => clearInterval(progressTimer));
    const toolCallId = stringMeta(meta, TOOL_CALL_ID_META_KEY);
    side.onCallFinished({ tool: name, session, role: caller.token.role, toolCallId, result });
    const images = (result.images ?? []).map((image) => ({ type: "image" as const, data: image.data, mimeType: image.mimeType }));
    return { content: [{ type: "text" as const, text: result.text }, ...images], isError: result.isError ?? false };
  });

  server.setNotificationHandler(CancelledNotificationSchema, ({ params }) => {
    if (params.requestId === undefined) return;
    side.runningCalls.cancel(callKey(caller, callerSession(params._meta, caller), params.requestId));
  });

  return server;
}

async function runTool(tool: Tool, input: JsonObject, context: ToolContext): Promise<ToolResult> {
  try {
    return await tool.call(input, context);
  } catch (error) {
    return { text: error instanceof Error ? error.message : String(error), isError: true };
  }
}

function callerSession(meta: { [key: string]: unknown } | undefined, caller: McpCaller): SessionId {
  const session = knownSession(meta, caller);
  if (session === undefined) {
    throw new McpError(
      ErrorCode.InvalidParams,
      `A fixed-token call needs _meta["${SESSION_META_KEY}"] or the Harness-Bridge-Session header`,
    );
  }
  return session;
}

function knownSession(meta: { [key: string]: unknown } | undefined, caller: McpCaller): SessionId | undefined {
  if (caller.token.kind === "issued") return caller.token.session;
  const session = stringMeta(meta, SESSION_META_KEY) ?? caller.sessionHeader;
  return session ? (session as SessionId) : undefined;
}

function stringMeta(meta: { [key: string]: unknown } | undefined, key: string): string | undefined {
  const value = meta?.[key];
  return typeof value === "string" && value !== "" ? value : undefined;
}
