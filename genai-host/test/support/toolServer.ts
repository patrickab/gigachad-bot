/** Test support for tool modules: a tool server over a test's tools, an MCP client for it, a fake engine and fake `ToolDeps`. */
import { EngineError, type Engine, type InjectedContext, type Json, type McpServer, type SessionId, type SessionSummary, type TurnId } from "harness-bridge";
import { createToolServer, type RunningToolServer, type Tool, type ToolServer } from "harness-bridge/tools";
import type { ThreadRecords } from "../../src/engine/threadSetup";
import { callMcpTool, initializeMcp, listMcpTools, type McpHttpEntry, type McpListedTool, type McpToolResult } from "../../../packages/harness-bridge/test/support/mcpClient";
import type { BackendRequest } from "../../src/tools/backend";
import type { PublishedUiPart, SecretStore, ToolDeps } from "../../src/tools/deps";

const SERVER_NAME = "gigachad";

export const TEST_SESSION = "tool-test-session" as SessionId;
export const TEST_ROLE = "worker";

/** Thread records of a backend that stores nothing about any thread. */
export const NO_RECORDS: ThreadRecords = {
  threadConfig: async () => undefined,
  createThreadConfig: async () => true,
  hasPlugins: async () => false,
};

export type ToolClient = {
  listTools(): Promise<McpListedTool[]>;
  /** `tools/call`; a JSON-RPC error answers as a failed result holding its message. */
  callTool(name: string, args?: { [key: string]: Json }): Promise<McpToolResult>;
};

export type TestToolServer = ToolClient & {
  server: ToolServer;
  close(): Promise<void>;
};

/** Serves `tools` with a token issued for all of them, bound to `session` and `role`, and initializes MCP. */
export async function startToolServer(options: {
  tools: readonly Tool[];
  session?: SessionId;
  role?: string;
}): Promise<TestToolServer> {
  const server = await createToolServer({
    name: SERVER_NAME,
    engine: sendingEngine(),
    tools: options.tools,
  });
  try {
    const client = await connectSession(server, options.session ?? TEST_SESSION, options.role);
    return { ...client, server, close: () => server.close() };
  } catch (error) {
    await server.close();
    throw error;
  }
}

/** A client of `server` with a grant for all its tools, bound to `session`. */
export async function connectSession(server: RunningToolServer, session: SessionId, role = TEST_ROLE): Promise<ToolClient> {
  const grant = server.issue({ role, tools: [...server.toolNames] });
  await grant.bind(session);
  return connectMcpServer(grant.mcpServer);
}

/** A client of a thread's MCP `entry`, with the token it holds. */
export function connectMcpServer(entry: McpServer): Promise<ToolClient> {
  if (!("url" in entry)) throw new Error(`The MCP entry ${entry.name} is expected to be an HTTP one`);
  return connect({ url: entry.url, headers: entry.headers ?? {} });
}

/** A client of `server` with its fixed token, which names its session itself, as a terminal Pi does. */
export function connectTerminal(server: RunningToolServer, fixedToken: string, session: SessionId): Promise<ToolClient> {
  const headers = { Authorization: `Bearer ${fixedToken}`, "Harness-Bridge-Session": session };
  return connect({ url: `${server.url}/mcp`, headers });
}

// Not the SDK's client: a test must see what any harness sees
async function connect(entry: McpHttpEntry): Promise<ToolClient> {
  await initializeMcp(entry);
  return {
    listTools: () => listMcpTools(entry),
    callTool: (name, args = {}) => callMcpTool(entry, name, args),
  };
}

type FakeSession = Pick<SessionSummary, "id" | "title" | "workspace" | "status" | "updatedAt" | "archived" | "visibility">;

/** An idle session that just changed, but for `details`. */
export function fakeSession(id: string, details: Partial<Omit<FakeSession, "id">> = {}): FakeSession {
  const session = { title: "", workspace: `/work/${id}`, status: "idle", updatedAt: new Date().toISOString(), archived: false, visibility: "listed" } as const;
  return { ...session, ...details, id: id as SessionId };
}

/** An engine over `sessions`, which a test may change at any time. It lists, looks up and injects; nothing else. */
export class FakeSessionEngine {
  readonly sessions = new Map<SessionId, FakeSession>();
  readonly injections: { session: SessionId; context: InjectedContext }[] = [];
  /** Sessions whose injections are refused, as while another process holds them. */
  readonly unreachable = new Set<SessionId>();
  /** Every call rejects, as while the engine restarts. */
  isDown = false;
  failedCallCount = 0;

  constructor(...sessions: FakeSession[]) {
    for (const session of sessions) this.sessions.set(session.id, session);
  }

  /** What the agent of `session` was given, oldest first. */
  textsTo(session: SessionId): string[] {
    return this.injections.filter((injection) => injection.session === session).map(({ context }) => context.text);
  }

  asEngine(): Engine {
    const engine: Pick<Engine, "getSession" | "list" | "injectContext"> = {
      getSession: async (id) => this.find(id) as SessionSummary,
      list: async () => this.listed(),
      injectContext: async (id, context) => {
        this.find(id);
        if (this.unreachable.has(id)) this.fail("conflict");
        this.injections.push({ session: id, context });
        return { into: "started", turn: "turn-1" as TurnId };
      },
    };
    return engine as Engine;
  }

  private listed(): Awaited<ReturnType<Engine["list"]>> {
    if (this.isDown) this.fail("unavailable");
    const items = [...this.sessions.values()].filter((session) => !session.archived);
    return { items: items as SessionSummary[], nextCursor: null };
  }

  private find(id: SessionId): FakeSession {
    if (this.isDown) this.fail("unavailable");
    return this.sessions.get(id) ?? this.fail("not_found");
  }

  private fail(code: "conflict" | "unavailable" | "not_found"): never {
    if (code !== "not_found") this.failedCallCount += 1;
    throw new EngineError(code, `the fake engine answers ${code}`);
  }
}

export type FakeToolDeps = ToolDeps & {
  wakes: { session: SessionId; line: string }[];
  injections: { session: SessionId; context: InjectedContext }[];
  publishedUiParts: PublishedUiPart[];
  errorNotices: { session: SessionId; text: string }[];
  statuses: { session: SessionId; key: string; text: string | null }[];
  /** What tools registered with `lifecycle.onStarted`; nothing runs them but the test. */
  startedHooks: (() => Promise<void>)[];
  /** What tools registered with `lifecycle.onClose`; nothing runs them but the test. */
  closeHooks: (() => Promise<void>)[];
};

export type ToolDepsOverrides = Partial<Omit<ToolDeps, "secrets">> & { secrets?: Partial<SecretStore> };

/** Answers of backend routes, keyed by method and path without query, e.g. `POST /runners`. */
export type BackendRoutes = { [route: string]: (body: unknown) => unknown };

/** A `requestBackend` answering from `routes`; a route not among them rejects as not faked. */
export function fakeBackendRequest(routes: BackendRoutes): BackendRequest {
  return async <Answer>(...[method, path, options]: Parameters<BackendRequest>) => {
    const route = `${method} ${path.split("?")[0]}`;
    const answer = routes[route] ?? (() => notFaked(route));
    return (await answer(options?.body)) as Answer;
  };
}

/**
 * A `ToolDeps` that records what tools hand it and knows no session. `overrides` replace its parts; secrets and models
 * reject as not faked, hooks for a deleted session are dropped.
 */
export function fakeToolDeps(overrides: ToolDepsOverrides = {}): FakeToolDeps {
  const wakes: FakeToolDeps["wakes"] = [];
  const injections: FakeToolDeps["injections"] = [];
  const publishedUiParts: FakeToolDeps["publishedUiParts"] = [];
  const errorNotices: FakeToolDeps["errorNotices"] = [];
  const statuses: FakeToolDeps["statuses"] = [];
  const startedHooks: FakeToolDeps["startedHooks"] = [];
  const closeHooks: FakeToolDeps["closeHooks"] = [];
  const { secrets: secretOverrides, ...depsOverrides } = overrides;
  return {
    wakes,
    injections,
    publishedUiParts,
    errorNotices,
    statuses,
    startedHooks,
    closeHooks,
    sessionWorkspace: async () => undefined,
    isReadOnlySession: async () => false,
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
    askAside: async () => notFaked("askAside"),
    askCheapModel: async () => notFaked("askCheapModel"),
    requestBackend: fakeBackendRequest({}),
    lifecycle: {
      onStarted: (hook) => void startedHooks.push(hook),
      onSessionDeleted: () => undefined,
      onClose: (hook) => void closeHooks.push(hook),
    },
    ...depsOverrides,
    secrets: {
      request: async () => notFaked("secrets.request"),
      allowedNames: async () => notFaked("secrets.allowedNames"),
      resolve: async () => notFaked("secrets.resolve"),
      usePasskey: async () => notFaked("secrets.usePasskey"),
      requestPasskey: async () => notFaked("secrets.requestPasskey"),
      storePasskey: async () => notFaked("secrets.storePasskey"),
      ...secretOverrides,
    },
  };
}

function notFaked(part: string): never {
  throw new Error(`fakeToolDeps: ${part} is not faked by this test`);
}

/** An `Engine` that only takes `send`. */
function sendingEngine(): Engine {
  const send: Engine["send"] = async () => "turn-1" as TurnId;
  return new Proxy({ send } as Engine, {
    get(target, property) {
      if (property in target) return target[property as keyof Engine];
      throw new Error(`The test engine fakes only send, not ${String(property)}`);
    },
  });
}
