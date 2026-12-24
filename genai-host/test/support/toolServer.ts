// Test support for the tool modules of gigachad's MCP tool server (contract gigachad-tool-server, "Seam types"):
// a harness-bridge kit server over a test's tools, reached over plain HTTP JSON-RPC like a harness, and a fake
// `ToolDeps` (src/tools/deps.ts). Tool tests drive their tools only through it.
// - The MCP client is hand-written (no SDK import) after the kit contract's "What a client can rely on": one POST
//   to `/mcp` per message, stateless, answers read as `application/json` or a `message` event of `text/event-stream`
// - The fake engine implements only `send` (recorded; the kit's wake of a bound session); any other method throws
// - `close()` must run after every test (e.g. in `afterEach`): it stops the server and aborts running calls
import type { Engine, InjectedContext, Json, SessionId, TurnId } from "harness-bridge";
import { createToolServer, type Tool, type ToolServer, type UiOnlyPart } from "harness-bridge/tools";
import type { PublishedUiPart, SecretStore, ToolDeps, PluginStore, WidgetStore, WorkspaceActions } from "../../src/tools/deps";

const SERVER_NAME = "gigachad";
const PROTOCOL_VERSION = "2025-06-18";
const CLIENT_INFO = { name: "genai-host-tool-test", version: "0.0.0" };

export const TEST_SESSION = "tool-test-session" as SessionId;
export const TEST_ROLE = "worker";

export type SendCall = { session: SessionId; input: Parameters<Engine["send"]>[1] };
export type ListedTool = { name: string; description?: string; inputSchema?: Json };
export type CalledToolResult = { text: string; isError: boolean };

export type TestToolServer = {
  server: ToolServer;
  /** Every `engine.send` the kit made: a wake of the bound session is one steer send. */
  sendCalls: SendCall[];
  /** Every part the kit handed to `onUiOnly` (results carrying `uiOnly`). */
  uiOnlyParts: UiOnlyPart[];
  /** `tools/list` with the session's token. */
  listTools(): Promise<ListedTool[]>;
  /** `tools/call`; a JSON-RPC error answers as a failed result holding its message. */
  callTool(name: string, args?: { [key: string]: Json }): Promise<CalledToolResult>;
  close(): Promise<void>;
};

/** Serves `tools` with a token issued for all of them, bound to `session` and `role`, and initializes MCP. */
export async function startToolServer(options: {
  tools: readonly Tool[];
  session?: SessionId;
  role?: string;
}): Promise<TestToolServer> {
  const sendCalls: SendCall[] = [];
  const uiOnlyParts: UiOnlyPart[] = [];
  const server = await createToolServer({
    name: SERVER_NAME,
    engine: recordingEngine(sendCalls),
    tools: options.tools,
    onUiOnly: (part) => uiOnlyParts.push(part),
  });
  const grant = server.issue({ role: options.role ?? TEST_ROLE, tools: options.tools.map((tool) => tool.name) });
  await grant.bind(options.session ?? TEST_SESSION);
  if (!("url" in grant.mcpServer)) throw new Error("The kit's grant is expected to be an HTTP MCP entry");
  const endpoint: McpEndpoint = { url: grant.mcpServer.url, headers: grant.mcpServer.headers ?? {} };
  try {
    await initialize(endpoint);
  } catch (error) {
    await server.close();
    throw error;
  }
  return {
    server,
    sendCalls,
    uiOnlyParts,
    listTools: () => listTools(endpoint),
    callTool: (name, args = {}) => callTool(endpoint, name, args),
    close: () => server.close(),
  };
}

export type FakeToolDeps = ToolDeps & {
  wakes: { session: SessionId; line: string }[];
  injections: { session: SessionId; context: InjectedContext }[];
  publishedUiParts: PublishedUiPart[];
  errorNotices: { session: SessionId; text: string }[];
  statuses: { session: SessionId; key: string; text: string | null }[];
};

export type ToolDepsOverrides = Partial<Omit<ToolDeps, "secrets" | "widgets" | "plugins" | "workspaces">> & { workspaces?: Partial<WorkspaceActions>; plugins?: Partial<PluginStore>; secrets?: Partial<SecretStore>; widgets?: Partial<WidgetStore> };

/**
 * A `ToolDeps` that records wakes, injections, published UI-only parts, status lines and error notices; every part a
 * test passes replaces the default.
 * Defaults: no known session (`sessionWorkspace` undefined, not read-only, `listSessions` empty), secrets reject as not faked.
 */
export function fakeToolDeps(overrides: ToolDepsOverrides = {}): FakeToolDeps {
  const wakes: FakeToolDeps["wakes"] = [];
  const injections: FakeToolDeps["injections"] = [];
  const publishedUiParts: FakeToolDeps["publishedUiParts"] = [];
  const errorNotices: FakeToolDeps["errorNotices"] = [];
  const statuses: FakeToolDeps["statuses"] = [];
  const { secrets: secretOverrides, widgets: widgetOverrides, plugins: pluginOverrides, workspaces: workspaceOverrides, ...depsOverrides } = overrides;
  return {
    wakes,
    injections,
    publishedUiParts,
    errorNotices,
    statuses,
    sessionWorkspace: async () => undefined,
    isReadOnlySession: async () => false,
    listSessions: async () => [],
    wake: async (session, line) => {
      wakes.push({ session, line });
    },
    injectContext: async (session, context) => {
      injections.push({ session, context });
    },
    publishUiPart: async (part) => {
      publishedUiParts.push(part);
    },
    notifyError: async (session, text) => {
      errorNotices.push({ session, text });
    },
    status: (session, key, text) => {
      statuses.push({ session, key, text });
    },
    ...depsOverrides,
    secrets: {
      request: async () => notFaked("secrets.request"),
      allowedNames: async () => notFaked("secrets.allowedNames"),
      resolve: async () => notFaked("secrets.resolve"),
      ...secretOverrides,
    },
    widgets: {
      save: async () => notFaked("widgets.save"),
      read: async () => notFaked("widgets.read"),
      ...widgetOverrides,
    },
    plugins: {
      list: async () => notFaked("plugins.list"),
      call: async () => notFaked("plugins.call"),
      ...pluginOverrides,
    },
    workspaces: {
      review: async () => notFaked("workspaces.review"),
      mergeNow: async () => notFaked("workspaces.mergeNow"),
      holdMerge: async () => notFaked("workspaces.holdMerge"),
      resumeMerge: async () => notFaked("workspaces.resumeMerge"),
      requestWorktree: async () => notFaked("workspaces.requestWorktree"),
      ...workspaceOverrides,
    },
  };
}

function notFaked(part: string): never {
  throw new Error(`fakeToolDeps: ${part} is not faked by this test`);
}

/** An `Engine` whose `send` is recorded; the kit calls nothing else. */
function recordingEngine(sendCalls: SendCall[]): Engine {
  const send: Engine["send"] = async (session, input) => {
    sendCalls.push({ session, input });
    return `turn-${sendCalls.length}` as TurnId;
  };
  return new Proxy({ send } as Engine, {
    get(target, property) {
      if (property in target) return target[property as keyof Engine];
      throw new Error(`The test engine fakes only send, not ${String(property)}`);
    },
  });
}

// --- A minimal MCP client over Streamable HTTP ---

type McpEndpoint = { url: string; headers: Record<string, string> };
type JsonRpcResponse = { result?: Json; error?: { code: number; message: string } };
type ToolCallContent = { type: string; text?: string };

async function initialize(endpoint: McpEndpoint): Promise<void> {
  const params = { protocolVersion: PROTOCOL_VERSION, capabilities: {}, clientInfo: CLIENT_INFO };
  const response = await request(endpoint, "initialize", params);
  throwOnError(response, "initialize");
  await notify(endpoint, "notifications/initialized");
}

async function listTools(endpoint: McpEndpoint): Promise<ListedTool[]> {
  const response = await request(endpoint, "tools/list", {});
  throwOnError(response, "tools/list");
  return (response.result as { tools: ListedTool[] }).tools;
}

async function callTool(endpoint: McpEndpoint, name: string, args: { [key: string]: Json }): Promise<CalledToolResult> {
  const response = await request(endpoint, "tools/call", { name, arguments: args });
  if (response.error !== undefined) return { text: response.error.message, isError: true };
  const { content, isError } = response.result as { content: ToolCallContent[]; isError?: boolean };
  const textParts = content.flatMap((part) => (part.type === "text" && part.text !== undefined ? [part.text] : []));
  return { text: textParts.join("\n"), isError: isError ?? false };
}

async function request(endpoint: McpEndpoint, method: string, params: Json): Promise<JsonRpcResponse> {
  const response = await post(endpoint, { jsonrpc: "2.0", id: crypto.randomUUID(), method, params });
  if (response.status !== 200) throw new Error(`MCP ${method} answered HTTP ${response.status}: ${await response.text()}`);
  const isEventStream = response.headers.get("content-type")?.startsWith("text/event-stream") ?? false;
  if (!isEventStream) return (await response.json()) as JsonRpcResponse;
  const answer = firstMessageEventData(await response.text());
  if (answer === undefined) throw new Error(`MCP ${method} answered an event stream without a message event`);
  return JSON.parse(answer) as JsonRpcResponse;
}

/** The data of the first `message` event (the default event type) of a server-sent event stream. */
function firstMessageEventData(stream: string): string | undefined {
  for (const block of stream.replace(/\r\n?/g, "\n").split("\n\n")) {
    const fields = block.split("\n").map((line) => /^([^:]*):? ?(.*)$/.exec(line)!);
    const eventType = fields.findLast(([, field]) => field === "event")?.[2] ?? "message";
    const dataLines = fields.filter(([, field]) => field === "data").map(([, , value]) => value);
    if (eventType === "message" && dataLines.length > 0) return dataLines.join("\n");
  }
  return undefined;
}

async function notify(endpoint: McpEndpoint, method: string): Promise<void> {
  const response = await post(endpoint, { jsonrpc: "2.0", method });
  await response.body?.cancel();
  if (!response.ok) throw new Error(`MCP ${method} answered HTTP ${response.status}`);
}

function post(endpoint: McpEndpoint, message: Json): Promise<Response> {
  return fetch(endpoint.url, {
    method: "POST",
    headers: {
      ...endpoint.headers,
      "Content-Type": "application/json",
      Accept: "application/json, text/event-stream",
    },
    body: JSON.stringify(message),
  });
}

function throwOnError(response: JsonRpcResponse, method: string): void {
  if (response.error === undefined) return;
  throw new Error(`MCP ${method} failed with ${response.error.code}: ${response.error.message}`);
}
