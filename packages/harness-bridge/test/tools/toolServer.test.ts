import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { McpClient, StreamableHttpTransport } from "@earendil-works/pi-mcp";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StreamableHTTPClientTransport } from "@modelcontextprotocol/sdk/client/streamableHttp.js";
import { mkdtemp, readFile, rm, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  EngineError,
  type Engine,
  type HarnessId,
  type InjectedContext,
  type InjectResult,
  type Json,
  type McpServer,
  type ModelId,
  type SessionId,
  type SessionSummary,
  type TurnId,
} from "../../src/contract";
import {
  createToolServer,
  type Tool,
  type ToolContext,
  type ToolResult,
  type ToolServer,
  type ThreadItemPart,
  type ToolServerOptions,
} from "../../src/tools";
import { FakeEngine, fakeHarness } from "../support/fakeEngine";

const FIXED_TOKEN = "f".repeat(64);
const SESSION = "session-1" as SessionId;
const INVALID_PARAMS = -32602;
/** More than a wake line may hold. */
const LONG_TEXT = `two\nlines ${"x".repeat(600)}`;

type RecordedCall = { tool: string; input: { [key: string]: Json }; session: SessionId; role: string };

let calls: RecordedCall[];
let lastContext: ToolContext | undefined;
let openServers: ToolServer[] = [];
let openClients: Client[] = [];
let temporaryDirectories: string[] = [];

function recordingTool(name: string, result: ToolResult = { text: `${name} done` }): Tool {
  return {
    name,
    description: `The ${name} tool`,
    inputSchema: { type: "object", properties: {} },
    async call(input, context) {
      calls.push({ tool: name, input, session: context.session, role: context.role });
      lastContext = context;
      return result;
    },
  };
}

const failingTool: Tool = {
  name: "fail",
  description: "Always throws",
  inputSchema: { type: "object" },
  async call() {
    throw new Error("the tool broke");
  },
};

const STEERING_HARNESS = fakeHarness("steering", ["steer"]);
const INJECTING_HARNESS = fakeHarness("injecting", ["steer", "injectContext"]);
const IDLE_CONTEXT_HARNESS = fakeHarness("idle-context", ["steer", "injectContext", "idleContext"]);

class WakeableEngine extends FakeEngine {
  readonly injectContextCalls: { session: SessionId; input: InjectedContext }[] = [];
  private readonly summaries = new Map<SessionId, SessionSummary>();

  override async createSession(input: Parameters<Engine["createSession"]>[0]): Promise<SessionSummary> {
    const summary = await super.createSession(input);
    this.summaries.set(summary.id, summary);
    return summary;
  }

  override getSession = async (id: SessionId): Promise<SessionSummary> => {
    const summary = this.summaries.get(id);
    if (summary === undefined) throw new EngineError("not_found", `Unknown session ${id}`);
    return summary;
  };

  override injectContext = async (session: SessionId, input: InjectedContext): Promise<InjectResult> => {
    this.injectContextCalls.push({ session, input });
    return { into: "started", turn: `turn-injected-${this.injectContextCalls.length}` as TurnId };
  };
}

async function startServer(overrides: Partial<ToolServerOptions> = {}) {
  const engine = new WakeableEngine([STEERING_HARNESS, INJECTING_HARNESS, IDLE_CONTEXT_HARNESS]);
  const server = await createToolServer({
    name: "consumer",
    engine,
    tools: [recordingTool("alpha"), recordingTool("beta"), failingTool],
    fixedTokens: [{ token: FIXED_TOKEN, role: "terminal", tools: ["alpha"] }],
    ...overrides,
  });
  openServers.push(server);
  return { server, engine };
}

async function createEngineSession(engine: FakeEngine, harness: HarnessId = STEERING_HARNESS.id): Promise<SessionId> {
  const agent = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
  const created = await engine.createSession({
    agent,
    harness,
    model: "model" as ModelId,
    workspace: "/workspace",
  });
  return created.id;
}

async function boundToken(server: ToolServer, tools: string[], session = SESSION): Promise<string> {
  const grant = server.issue({ role: "worker", tools });
  await grant.bind(session);
  return tokenOf(grant.mcpServer);
}

function tokenOf(mcpServer: McpServer): string {
  if (!("url" in mcpServer)) throw new Error("A grant's MCP entry is an HTTP entry");
  return mcpServer.headers!.Authorization!.slice("Bearer ".length);
}

/** `headers` go with every request. */
async function connectClient(server: ToolServer, token: string, headers: Record<string, string> = {}) {
  const transport = new StreamableHTTPClientTransport(new URL(`${server.url}/mcp`), {
    requestInit: { headers: { Authorization: `Bearer ${token}`, ...headers } },
  });
  const client = new Client({ name: "test-client", version: "1.0.0" });
  openClients.push(client);
  await client.connect(transport);
  return client;
}

async function callError(client: Client, params: Parameters<Client["callTool"]>[0]) {
  return client.callTool(params).then(
    () => undefined,
    (error: { code?: number }) => error,
  );
}

async function temporaryStatePath(): Promise<string> {
  const directory = await mkdtemp(join(tmpdir(), "tool-server-"));
  temporaryDirectories.push(directory);
  return join(directory, "tokens.json");
}

type StreamEvent = { id: string; event: string; data: any };

function eventReader(response: Response) {
  const reader = response.body!.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  return {
    async next(): Promise<StreamEvent> {
      while (true) {
        const end = buffer.indexOf("\n\n");
        if (end !== -1) {
          const block = buffer.slice(0, end);
          buffer = buffer.slice(end + 2);
          const fields = Object.fromEntries(
            block
              .split("\n")
              .filter((field) => !field.startsWith(":"))
              .map((field) => [field.slice(0, field.indexOf(":")), field.slice(field.indexOf(":") + 2)]),
          );
          if (fields.event === undefined) continue;
          return { id: fields.id, event: fields.event, data: JSON.parse(fields.data) };
        }
        const chunk = await reader.read();
        if (chunk.done) throw new Error("The event stream ended");
        buffer += decoder.decode(chunk.value, { stream: true });
      }
    },
    cancel: () => reader.cancel(),
  };
}

function openEventStream(server: ToolServer, session: string, token = FIXED_TOKEN, lastEventId?: string) {
  const headers: Record<string, string> = { Authorization: `Bearer ${token}` };
  if (lastEventId !== undefined) headers["Last-Event-ID"] = lastEventId;
  return fetch(`${server.url}/sessions/${session}/events`, { headers });
}

beforeEach(() => {
  calls = [];
  lastContext = undefined;
});

afterEach(async () => {
  await Promise.all(openClients.map((client) => client.close()));
  await Promise.all(openServers.map((server) => server.close()));
  await Promise.all(temporaryDirectories.map((directory) => rm(directory, { recursive: true, force: true })));
  openClients = [];
  openServers = [];
  temporaryDirectories = [];
});

describe("issued tokens", () => {
  test("a bound token lists exactly its grant's tools and a call reaches the tool with its session and role", async () => {
    const { server } = await startServer();
    const client = await connectClient(server, await boundToken(server, ["beta", "alpha"]));

    expect(client.getServerVersion()?.name).toBe("consumer");
    const { tools } = await client.listTools();
    expect(tools).toEqual([
      { name: "alpha", description: "The alpha tool", inputSchema: { type: "object", properties: {} } },
      { name: "beta", description: "The beta tool", inputSchema: { type: "object", properties: {} } },
    ]);

    const result = await client.callTool({ name: "beta", arguments: { value: 3 } });
    expect(result).toEqual({ content: [{ type: "text", text: "beta done" }], isError: false });
    expect(calls).toEqual([{ tool: "beta", input: { value: 3 }, session: SESSION, role: "worker" }]);
  });

  test("a tool of another grant and an unknown tool answer -32602 without running", async () => {
    const { server } = await startServer();
    const client = await connectClient(server, await boundToken(server, ["alpha"]));

    for (const name of ["beta", "nowhere"]) {
      expect(await callError(client, { name, arguments: {} })).toMatchObject({ code: INVALID_PARAMS });
    }
    expect(calls).toEqual([]);
  });

  test("unbound, revoked and unknown tokens answer 401", async () => {
    const { server } = await startServer();
    const unbound = tokenOf(server.issue({ role: "worker", tools: ["alpha"] }).mcpServer);
    const revokedByGrant = server.issue({ role: "worker", tools: ["alpha"] });
    await revokedByGrant.bind("session-2" as SessionId);
    await revokedByGrant.revoke();
    const revokedBySession = await boundToken(server, ["alpha"], "session-3" as SessionId);
    await server.revoke("session-3" as SessionId);

    for (const token of [unbound, tokenOf(revokedByGrant.mcpServer), revokedBySession, "0".repeat(64)]) {
      const response = await fetch(`${server.url}/mcp`, {
        method: "POST",
        headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
        body: "{}",
      });
      expect(response.status).toBe(401);
    }
    const withoutHeader = await fetch(`${server.url}/mcp`, { method: "POST", body: "{}" });
    expect(withoutHeader.status).toBe(401);
  });

  test("a result's images follow its text as MCP image content", async () => {
    const pixel = { data: "aGVsbG8=", mimeType: "image/jpeg" };
    const { server } = await startServer({ tools: [recordingTool("shot", { text: "800x500", images: [pixel] })], fixedTokens: [] });
    const client = await connectClient(server, await boundToken(server, ["shot"]));

    const result = await client.callTool({ name: "shot" });

    expect(result).toEqual({
      content: [
        { type: "text", text: "800x500" },
        { type: "image", data: "aGVsbG8=", mimeType: "image/jpeg" },
      ],
      isError: false,
    });
  });

  test("a throwing tool is an isError result with its message", async () => {
    const { server } = await startServer();
    const client = await connectClient(server, await boundToken(server, ["fail"]));

    const result = await client.callTool({ name: "fail" });
    expect(result).toEqual({ content: [{ type: "text", text: "the tool broke" }], isError: true });
  });

  test("bound tokens survive a new server on the same statePath, revoked ones do not", async () => {
    const statePath = await temporaryStatePath();
    const { server } = await startServer({ statePath });
    const kept = await boundToken(server, ["alpha"]);
    const revoked = await boundToken(server, ["alpha"], "session-2" as SessionId);
    await server.revoke("session-2" as SessionId);
    await server.close();
    expect((await stat(statePath)).mode & 0o777).toBe(0o600);

    const { server: restarted } = await startServer({ statePath });
    const client = await connectClient(restarted, kept);
    await client.callTool({ name: "alpha" });
    expect(calls.map((call) => call.session)).toEqual([SESSION]);
    await expect(connectClient(restarted, revoked)).rejects.toMatchObject({ code: 401 });
  });

  test("a session's latest bound grant is named with the entry it was issued with, also after a restart", async () => {
    const statePath = await temporaryStatePath();
    const { server } = await startServer({ statePath });
    const later = server.issue({ role: "reviewer", tools: ["beta"] });
    const earlier = server.issue({ role: "worker", tools: ["alpha"] });
    await earlier.bind(SESSION);
    await later.bind(SESSION);
    const latest = { role: "reviewer", tools: ["beta"], mcpServer: later.mcpServer };
    expect(server.latestGrant(SESSION)).toEqual(latest);
    await server.close();

    const { server: restarted } = await startServer({ statePath, port: Number(new URL(server.url).port) });
    expect(restarted.latestGrant(SESSION)).toEqual(latest);
  });

  test("no grant is named for an unknown session, an unbound grant or a revoked one", async () => {
    const { server } = await startServer();
    const kept = server.issue({ role: "worker", tools: ["alpha"] });
    const revoked = server.issue({ role: "worker", tools: ["beta"] });
    expect(server.latestGrant(SESSION)).toBeUndefined();
    await kept.bind(SESSION);
    await revoked.bind(SESSION);

    await revoked.revoke();
    expect(server.latestGrant(SESSION)?.mcpServer).toEqual(kept.mcpServer);
    expect(server.latestGrant("session-2" as SessionId)).toBeUndefined();
    await server.revoke(SESSION);
    expect(server.latestGrant(SESSION)).toBeUndefined();
  });

  test("a malformed state file rejects createToolServer", async () => {
    const statePath = await temporaryStatePath();
    await Bun.write(statePath, "{ not json");
    await expect(startServer({ statePath })).rejects.toMatchObject({ code: "invalid_input" });
    expect(await readFile(statePath, "utf8")).toBe("{ not json");
  });

  test("a running call's signal aborts when the server closes", async () => {
    let markStarted: () => void;
    const started = new Promise<void>((resolve) => (markStarted = resolve));
    let markAborted: () => void;
    const aborted = new Promise<void>((resolve) => (markAborted = resolve));
    const waitingTool: Tool = {
      name: "wait",
      description: "Waits until aborted",
      inputSchema: { type: "object" },
      call: (_input, context) =>
        new Promise((resolve) => {
          context.signal.addEventListener("abort", () => {
            markAborted();
            resolve({ text: "aborted" });
          });
          markStarted();
        }),
    };
    const { server } = await startServer({ tools: [waitingTool], fixedTokens: [] });
    const client = await connectClient(server, await boundToken(server, ["wait"]));

    const pending = client.callTool({ name: "wait" }).catch(() => null);
    await started;
    await server.close();
    await aborted;
    await pending;
  });

  test("a call longer than its client's request timeout is kept alive by progress", async () => {
    const slowTool: Tool = {
      name: "slow",
      description: "Answers after a while",
      inputSchema: { type: "object" },
      call: async () => {
        await Bun.sleep(600);
        return { text: "finally" };
      },
    };
    const { server } = await startServer({ tools: [slowTool], fixedTokens: [], progressIntervalMs: 50 });
    const client = await connectClient(server, await boundToken(server, ["slow"]));

    const result = await client.callTool({ name: "slow" }, undefined, { timeout: 300, resetTimeoutOnProgress: true, onprogress: () => {} });

    expect(result.content).toEqual([{ type: "text", text: "finally" }]);
  });

  test("a running call's signal aborts when its client leaves", async () => {
    const started = Promise.withResolvers<void>();
    const aborted = Promise.withResolvers<void>();
    const waitingTool: Tool = {
      name: "wait",
      description: "Waits until aborted",
      inputSchema: { type: "object" },
      call: async (_input, context) => {
        context.signal.addEventListener("abort", () => aborted.resolve());
        started.resolve();
        await aborted.promise;
        return { text: "aborted" };
      },
    };
    const { server } = await startServer({ tools: [waitingTool], fixedTokens: [] });
    const token = await boundToken(server, ["wait"]);
    const leaving = new AbortController();
    const response = fetch(`${server.url}/mcp`, {
      method: "POST",
      signal: leaving.signal,
      headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json", Accept: "application/json, text/event-stream" },
      body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/call", params: { name: "wait", arguments: {} } }),
    }).then((answer) => answer.text()).catch(() => "");
    await started.promise;
    leaving.abort();
    await aborted.promise;
    await response;
  });
});

describe("cancelling a call", () => {
  /** A server whose tool `wait` runs until aborted or released, and what became of its calls by their `name` input. */
  async function startWaitingServer() {
    const release = Promise.withResolvers<void>();
    const running = new Set<string>();
    const aborted = new Set<string>();
    const waitingTool: Tool = {
      name: "wait",
      description: "Waits until aborted",
      inputSchema: { type: "object" },
      call: async (input, context) => {
        const name = String((input as { name: string }).name);
        const left = new Promise<void>((resolve) => context.signal.addEventListener("abort", () => resolve(void aborted.add(name))));
        running.add(name);
        await Promise.race([left, release.promise]);
        return { text: "done" };
      },
    };
    const { server } = await startServer({
      tools: [waitingTool],
      fixedTokens: [{ token: FIXED_TOKEN, role: "terminal", tools: ["wait"] }],
    });
    const post = (token: string, message: object, headers: Record<string, string> = {}) =>
      fetch(`${server.url}/mcp`, {
        method: "POST",
        headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json", Accept: "application/json, text/event-stream", ...headers },
        body: JSON.stringify({ jsonrpc: "2.0", ...message }),
      });
    const answers: Promise<string>[] = [];
    return {
      server,
      aborted,
      /** Starts a call under the request id 1; answers once its tool runs. */
      async call(token: string, name: string, headers?: Record<string, string>): Promise<void> {
        answers.push(post(token, { id: 1, method: "tools/call", params: { name: "wait", arguments: { name } } }, headers).then((answer) => answer.text()));
        while (!running.has(name)) await Bun.sleep(1);
      },
      /** Cancels the request id 1; the tools have heard of it when this answers. */
      async cancel(token: string, headers?: Record<string, string>): Promise<void> {
        expect((await post(token, { method: "notifications/cancelled", params: { requestId: 1 } }, headers)).status).toBe(202);
        await Bun.sleep(20);
      },
      async finish(): Promise<void> {
        release.resolve();
        await Promise.all(answers);
      },
    };
  }

  test("a cancel aborts the call of its own session, never one of another session or token with the same id", async () => {
    const { server, aborted, call, cancel, finish } = await startWaitingServer();
    const own = await boundToken(server, ["wait"]);
    const sameSession = await boundToken(server, ["wait"]);
    const other = await boundToken(server, ["wait"], "session-2" as SessionId);
    await call(own, "own");
    await call(sameSession, "same session, other token");
    await call(other, "other session");

    await cancel(own);
    expect([...aborted]).toEqual(["own"]);
    await finish();
  });

  test("a fixed token's cancel reaches only the session its connection names", async () => {
    const { aborted, call, cancel, finish } = await startWaitingServer();
    await call(FIXED_TOKEN, "a", { "Harness-Bridge-Session": "pi-a" });
    await call(FIXED_TOKEN, "b", { "Harness-Bridge-Session": "pi-b" });

    await cancel(FIXED_TOKEN);
    expect([...aborted]).toEqual([]);
    await cancel(FIXED_TOKEN, { "Harness-Bridge-Session": "pi-b" });
    expect([...aborted]).toEqual(["b"]);
    await finish();
  });

  test("a cancel that could mean two running calls aborts neither", async () => {
    const { server, aborted, call, cancel, finish } = await startWaitingServer();
    const token = await boundToken(server, ["wait"]);
    await call(token, "first process");
    await call(token, "second process");

    await cancel(token);
    expect([...aborted]).toEqual([]);
    await finish();
  });
});

describe("wake", () => {
  test("wake on a bound session of a harness declaring injectContext injects it with a required reaction", async () => {
    const { server, engine } = await startServer();
    const session = await createEngineSession(engine, INJECTING_HARNESS.id);
    await boundToken(server, ["alpha"], session);

    await server.wake(session, "the build finished");
    const source = { kind: "toolServer", server: "consumer" } as const;
    expect(engine.injectContextCalls).toEqual([
      {
        session,
        input: { text: "the build finished", summary: "the build finished", outcome: "info", source, react: true },
      },
    ]);
    expect(engine.sendCalls).toEqual([]);
  });

  test("wake on a bound session of a harness without injectContext is one steer send; an invalid line rejects without a send", async () => {
    const { server, engine } = await startServer();
    const session = await createEngineSession(engine, STEERING_HARNESS.id);
    await boundToken(server, ["alpha"], session);

    await server.wake(session, "the build finished");
    expect(engine.sendCalls).toEqual([
      { session, input: { message: [{ type: "text", text: "the build finished" }], delivery: "steer" } },
    ]);
    expect(engine.injectContextCalls).toEqual([]);

    for (const line of ["", "two\nlines", "x".repeat(501)]) {
      await expect(server.wake(session, line)).rejects.toMatchObject({ code: "invalid_input" });
    }
    expect(engine.sendCalls).toHaveLength(1);
  });

  test.each([
    { harness: IDLE_CONTEXT_HARNESS, react: false, injectedReact: false },
    { harness: IDLE_CONTEXT_HARNESS, react: true, injectedReact: true },
    { harness: INJECTING_HARNESS, react: false, injectedReact: true },
  ])("a wake with a text of its own injects it whole on $harness.id: react $react as $injectedReact", async ({ harness, react, injectedReact }) => {
    const { server, engine } = await startServer();
    const session = await createEngineSession(engine, harness.id);
    await boundToken(server, ["alpha"], session);

    await server.wake(session, { text: LONG_TEXT, summary: "one line", react });
    const injections = engine.injectContextCalls.map(({ input }) => input);
    expect(injections).toMatchObject([{ text: LONG_TEXT, summary: "one line", react: injectedReact }]);
  });

  test("a wake with a text of its own is a steer of that text on a harness without injectContext", async () => {
    const { server, engine } = await startServer();
    const session = await createEngineSession(engine, STEERING_HARNESS.id);
    await boundToken(server, ["alpha"], session);

    await server.wake(session, { text: LONG_TEXT, summary: "one line", react: false });
    expect(engine.sendCalls.map(({ input }) => input)).toEqual([{ message: [{ type: "text", text: LONG_TEXT }], delivery: "steer" }]);
  });

  test("a tool wakes its session through its context after the call returned", async () => {
    const { server, engine } = await startServer();
    const client = await connectClient(server, await boundToken(server, ["alpha"], await createEngineSession(engine)));

    await client.callTool({ name: "alpha" });
    await lastContext!.wake("later");
    expect(engine.sendCalls.map((call) => call.input.delivery)).toEqual(["steer"]);
  });
});

describe("status lines and notices", () => {
  const ORIGIN = { kind: "toolServer", server: "consumer" } as const;
  const expectedItems = (session: SessionId): ThreadItemPart[] => [
    { session, at: expect.any(String), item: { type: "status", origin: ORIGIN, key: "runs", text: "2 running" } },
    { session, at: expect.any(String), item: { type: "status", origin: ORIGIN, key: "runs", text: null } },
    { session, at: expect.any(String), item: { type: "notice", origin: ORIGIN, level: "warning", text: "slow" } },
  ];

  function reportingTool(): Tool {
    return {
      name: "runner",
      description: "Reports progress",
      inputSchema: { type: "object" },
      async call(_input, context) {
        context.status("runs", "2 running");
        context.status("runs", null);
        context.notice({ level: "warning", text: "slow" });
        return { text: "started" };
      },
    };
  }

  async function startReportingServer() {
    const items: ThreadItemPart[] = [];
    const { server } = await startServer({
      tools: [reportingTool()],
      fixedTokens: [{ token: FIXED_TOKEN, role: "terminal", tools: ["runner"] }],
      onThreadItem: (part) => items.push(part),
    });
    return { server, items };
  }

  function expectValidTimes(items: ThreadItemPart[]): void {
    for (const { at } of items) expect(Number.isNaN(Date.parse(at))).toBe(false);
  }

  test("set, cleared and raised inside a tool call reach onThreadItem with the server's origin", async () => {
    const { server, items } = await startReportingServer();
    const client = await connectClient(server, await boundToken(server, ["runner"]));

    await client.callTool({ name: "runner" });
    expect(items).toEqual(expectedItems(SESSION));
    expectValidTimes(items);
  });

  test("set, cleared and raised by the server after the call returned reach onThreadItem", async () => {
    const { server, items } = await startReportingServer();
    const client = await connectClient(server, await boundToken(server, ["runner"]));
    await client.callTool({ name: "runner" });
    items.length = 0;

    server.status(SESSION, "runs", "2 running");
    server.status(SESSION, "runs", null);
    server.notice(SESSION, { level: "warning", text: "slow" });
    expect(items).toEqual(expectedItems(SESSION));
    expectValidTimes(items);
  });

  test("a fixed-token client's items reach onThreadItem and its event stream", async () => {
    const { server, items } = await startReportingServer();
    const events = eventReader(await openEventStream(server, "pi-a"));
    const client = await connectClient(server, FIXED_TOKEN, { "Harness-Bridge-Session": "pi-a" });

    await client.callTool({ name: "runner" });
    expect(items).toEqual(expectedItems("pi-a" as SessionId));
    for (const item of items) expect(await events.next()).toMatchObject({ event: "thread-item", data: item });
    await events.cancel();
  });

  test("an empty status key rejects without an item", async () => {
    const { server, items } = await startReportingServer();
    expect(() => server.status(SESSION, "", "x")).toThrow(EngineError);
    expect(items).toEqual([]);
  });
});

describe("fixed tokens", () => {
  test("a fixed token lists exactly its own tools, and a tool outside them answers -32602 without running", async () => {
    const { server } = await startServer();
    const client = await connectClient(server, FIXED_TOKEN, { "Harness-Bridge-Session": "pi-a" });

    const { tools } = await client.listTools();
    expect(tools.map((tool) => tool.name)).toEqual(["alpha"]);
    expect(await callError(client, { name: "beta", arguments: {} })).toMatchObject({ code: INVALID_PARAMS });
    expect(calls).toEqual([]);
  });

  test("a fixed-token client names its session per call and per connection, and needs one", async () => {
    const { server } = await startServer();
    const perCall = await connectClient(server, FIXED_TOKEN);
    const perConnection = await connectClient(server, FIXED_TOKEN, { "Harness-Bridge-Session": "pi-b" });

    await perCall.callTool({ name: "alpha", _meta: { "harness-bridge/session": "pi-a" } });
    await perConnection.callTool({ name: "alpha" });
    await perConnection.callTool({ name: "alpha", _meta: { "harness-bridge/session": "pi-c" } });
    expect(calls.map(({ session, role }) => ({ session: session as string, role }))).toEqual([
      { session: "pi-a", role: "terminal" },
      { session: "pi-b", role: "terminal" },
      { session: "pi-c", role: "terminal" },
    ]);

    expect(await callError(perCall, { name: "alpha" })).toMatchObject({ code: INVALID_PARAMS });
    expect(calls).toHaveLength(3);
  });

  test("an issued token's session ignores _meta and the session header", async () => {
    const { server } = await startServer();
    const token = await boundToken(server, ["alpha"]);
    const client = await connectClient(server, token, { "Harness-Bridge-Session": "other" });

    await client.callTool({ name: "alpha", _meta: { "harness-bridge/session": "other" } });
    expect(calls[0]!.session).toBe(SESSION);
  });

  test("wake lines and notices reach the event stream and resume from a cursor without gap or repeat", async () => {
    const { server, engine } = await startServer();
    const live = await openEventStream(server, "pi-a");
    expect(live.status).toBe(200);
    expect(live.headers.get("Content-Type")).toBe("text/event-stream");
    const liveEvents = eventReader(live);

    await server.wake("pi-a" as SessionId, "one");
    await server.wake("pi-b" as SessionId, "elsewhere");
    server.notice("pi-a" as SessionId, { level: "warning", text: "two" });
    const first = await liveEvents.next();
    const second = await liveEvents.next();
    expect(first).toMatchObject({ event: "wake", data: { line: "one" } });
    expect(second).toMatchObject({ event: "thread-item", data: { session: "pi-a", item: { type: "notice", text: "two" } } });
    await liveEvents.cancel();
    expect(engine.sendCalls).toEqual([]);

    await server.wake("pi-a" as SessionId, "three");
    const resumed = eventReader(await openEventStream(server, "pi-a", FIXED_TOKEN, first.id));
    expect((await resumed.next()).event).toBe("thread-item");
    expect((await resumed.next()).data).toEqual({ line: "three" });
    await server.wake("pi-a" as SessionId, "four");
    expect((await resumed.next()).data).toEqual({ line: "four" });
    await resumed.cancel();
  });

  test("a foreign cursor answers 410 and an issued token cannot read an event stream", async () => {
    const { server } = await startServer();
    await server.wake("pi-a" as SessionId, "one");
    const { server: other } = await startServer();
    const otherEvents = eventReader(await openEventStream(other, "pi-a", FIXED_TOKEN));
    await other.wake("pi-a" as SessionId, "two");
    const foreignCursor = (await otherEvents.next()).id;
    await otherEvents.cancel();

    expect((await openEventStream(server, "pi-a", FIXED_TOKEN, foreignCursor)).status).toBe(410);
    expect((await openEventStream(server, "pi-a", FIXED_TOKEN, "garbage")).status).toBe(410);

    const issued = await boundToken(server, ["alpha"]);
    expect((await openEventStream(server, "pi-a", issued)).status).toBe(401);
  });
});

describe("invalid inputs", () => {
  test("createToolServer rejects duplicate tools, fixed tokens naming unknown tools and equal fixed tokens", async () => {
    const invalidOptions: Partial<ToolServerOptions>[] = [
      { tools: [recordingTool("alpha"), recordingTool("alpha")] },
      { fixedTokens: [{ token: FIXED_TOKEN, role: "terminal", tools: ["missing"] }] },
      {
        fixedTokens: [
          { token: FIXED_TOKEN, role: "terminal", tools: ["alpha"] },
          { token: FIXED_TOKEN, role: "other", tools: ["beta"] },
        ],
      },
    ];
    for (const overrides of invalidOptions) {
      const rejection = await startServer(overrides).catch((error: unknown) => error);
      expect(rejection).toBeInstanceOf(EngineError);
      expect(rejection).toMatchObject({ code: "invalid_input" });
    }
  });

  test("issue rejects a tool the server does not have", async () => {
    const { server } = await startServer();
    expect(() => server.issue({ role: "worker", tools: ["alpha", "missing"] })).toThrow(EngineError);
  });
});

test("a tool's listing follows the token's role", async () => {
  const tool: Tool = { ...recordingTool("alpha"), listingFor: (role) => ({ description: `for ${role}`, inputSchema: { type: "object" } }) };
  const { server } = await startServer({ tools: [tool], fixedTokens: [] });
  const client = await connectClient(server, await boundToken(server, ["alpha"]));
  expect((await client.listTools()).tools).toEqual([{ name: "alpha", description: "for worker", inputSchema: { type: "object" } }]);
});

test("each thread of one role gets its own asynchronous listing; a fixed token's listing gets no session", async () => {
  const tool: Tool = {
    ...recordingTool("alpha"),
    listingFor: async (_role, session) => ({
      description: `for ${session ?? "no session"}`,
      inputSchema: { type: "object", title: session ?? "no session" },
    }),
  };
  const { server } = await startServer({ tools: [tool] });
  const listed = async (token: string, headers?: Record<string, string>) =>
    (await (await connectClient(server, token, headers)).listTools()).tools;
  const listing = (session: string) => [
    { name: "alpha", description: `for ${session}`, inputSchema: { type: "object" as const, title: session } },
  ];

  for (const session of ["thread-a", "thread-b"]) {
    expect(await listed(await boundToken(server, ["alpha"], session as SessionId))).toEqual(listing(session));
  }
  expect(await listed(FIXED_TOKEN, { "Harness-Bridge-Session": SESSION })).toEqual(listing("no session"));
});

describe("calls of tools marked inOrder", () => {
  let effects: Json[];

  /** Records its input when it ends; an input with `slow` takes a moment. */
  const orderedTool: Tool = {
    name: "ordered",
    description: "Takes effect in order",
    inputSchema: { type: "object" },
    inOrder: true,
    async call({ id, slow }) {
      if (slow) await Bun.sleep(100);
      effects.push(id!);
      if (slow === "fail") throw new Error("failed");
      return { text: "ok" };
    },
  };

  const initialize = {
    id: 1,
    method: "initialize",
    params: { protocolVersion: "2025-06-18", capabilities: {}, clientInfo: { name: "c", version: "1" } },
  };

  beforeEach(() => {
    effects = [];
  });

  async function startOrderingServer() {
    const { server } = await startServer({
      tools: [orderedTool, recordingTool("alpha")],
      fixedTokens: [{ token: FIXED_TOKEN, role: "terminal", tools: ["ordered"] }],
      // Short: an answer's headers arrive with its first event, so a waiting call shows it is taken in by progress
      progressIntervalMs: 20,
    });
    const grant = server.issue({ role: "worker", tools: ["ordered", "alpha"] });
    await grant.bind(SESSION);
    const token = tokenOf(grant.mcpServer);
    await answered(server, token, initialize);
    return { server, token, grant };
  }

  /** Posts one message; resolves once the server has taken it in and, for a call, reports on it. */
  function post(server: ToolServer, token: string, message: { [key: string]: Json }, headers: Record<string, string> = {}): Promise<Response> {
    return fetch(`${server.url}/mcp`, {
      method: "POST",
      headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json", Accept: "application/json, text/event-stream", ...headers },
      body: JSON.stringify({ jsonrpc: "2.0", ...message }),
    });
  }

  const answered = async (...posted: Parameters<typeof post>) => (await post(...posted)).text();

  const call = (id: number, name = "ordered", input: { [key: string]: Json } = {}) => ({
    id,
    method: "tools/call",
    params: { name, arguments: { id, ...input }, _meta: { progressToken: id } },
  });

  test("take effect in the order of their ids, also when one fails and after a new client's initialize", async () => {
    const { server, token } = await startOrderingServer();
    for (const slow of [true, "fail"]) {
      effects = [];
      const later = await post(server, token, call(3));
      await Promise.all([answered(server, token, call(2, "ordered", { slow })), later.text()]);
      expect(effects).toEqual([2, 3]);
      await answered(server, token, initialize);
    }
  });

  test("make neither an unmarked call nor another token wait", async () => {
    const { server, token } = await startOrderingServer();
    const other = await boundToken(server, ["ordered"], "session-2" as SessionId);
    const waiting = await post(server, token, call(3));
    await answered(server, token, call(4, "alpha"));
    await answered(server, other, call(1));
    expect(calls.map((recorded) => recorded.tool)).toEqual(["alpha"]);
    expect(effects).toEqual([1]);
    await Promise.all([answered(server, token, call(2)), waiting.text()]);
    expect(effects).toEqual([1, 2, 3]);
  });

  // The time limit lies below the wait for a missing id, so no call here waited for one.
  test("are neither delayed nor reordered by requests that name no session", async () => {
    const { server } = await startOrderingServer();
    const named = { "Harness-Bridge-Session": SESSION };
    await answered(server, FIXED_TOKEN, initialize, named);
    const later = await post(server, FIXED_TOKEN, call(3), named);
    await answered(server, FIXED_TOKEN, call(2));
    await answered(server, FIXED_TOKEN, { ...initialize, id: 9 });
    expect(effects).toEqual([]);

    await Promise.all([answered(server, FIXED_TOKEN, call(2), named), later.text()]);
    await answered(server, FIXED_TOKEN, call(4), named);
    expect(effects).toEqual([2, 3, 4]);
  }, 1_500);

  test("give up a missing id", async () => {
    const { server, token } = await startOrderingServer();
    await answered(server, token, call(57));
    expect(effects).toEqual([57]);
  });

  test("never run once cancelled while waiting, and hold up no later one", async () => {
    const { server, token } = await startOrderingServer();
    const cancelled = await post(server, token, call(3));
    await post(server, token, { method: "notifications/cancelled", params: { requestId: 3 } });
    await cancelled.body!.cancel();
    await answered(server, token, call(2));
    await answered(server, token, call(4));
    expect(effects).toEqual([2, 4]);
  });

  test("never run once their token is revoked while they wait", async () => {
    const { server, token, grant } = await startOrderingServer();
    const waiting = await post(server, token, call(3));
    await grant.revoke();
    expect(await waiting.text()).toContain("cancelled before its turn");
    expect(effects).toEqual([]);
  });
});

// The order above relies on this of Pi's client, which an upgrade could change.
test("Pi's MCP client numbers its calls consecutively in the order it sends them", async () => {
  const sentIds: number[] = [];
  const { server } = await startServer();
  const client = new McpClient({ name: "pi", version: "1" });
  const recordingFetch = (input: string | URL, init?: RequestInit) => {
    const message = typeof init?.body === "string" ? JSON.parse(init.body) : {};
    if (message.method === "tools/call") sentIds.push(message.id - message.params.arguments.position);
    return fetch(input, init);
  };
  const headers = { Authorization: `Bearer ${await boundToken(server, ["alpha"])}` };
  await client.connect(new StreamableHttpTransport({ url: `${server.url}/mcp`, headers, fetch: recordingFetch }));
  await Promise.all([0, 1, 2, 3].map((position) => client.callTool("alpha", { position })));
  await client.close();
  expect(sentIds).toHaveLength(4);
  expect(new Set(sentIds).size).toBe(1);
});
