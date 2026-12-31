// The tool host: which tools each caller reaches, its messages, running sessions and tool factory hooks.
import { afterEach, describe, expect, spyOn, test } from "bun:test";
import { $, type Server } from "bun";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { EngineError, type AgentDefinition, type Engine, type Json, type SessionId } from "harness-bridge";
import type { Tool } from "harness-bridge/tools";
import { createEngineBridge, type EngineBridge } from "../../src/engine/index.ts";
import { registerBrowserTools } from "../../src/tools/browser.ts";
import type { ToolDeps, ToolFactory, ToolLifecycle } from "../../src/tools/deps.ts";
import { createBrowserSessions, type BrowserCommandRunner } from "../../src/tools/browserSessions.ts";
import { startToolHost, type ToolHost, type ToolHostOptions } from "../../src/tools/host.ts";
import { registerProcessTools, runningTerminal } from "../../src/tools/process.ts";
import { sessionLogTools } from "../../src/tools/sessionLog.ts";
import { createZettelkastenTools } from "../../src/tools/zettelkasten.ts";
import { firstStreamMessage, temporaryFolder } from "../support/fixtures.ts";
import { connectMcpServer, connectSession, connectTerminal, fakeSession, FakeSessionEngine, NO_RECORDS, TEST_SESSION, type ToolClient } from "../support/toolServer.ts";
import { cleanUpTerminals, temporaryTerminalOptions, waitFor } from "./terminalHarness.ts";

const BACKEND_TOKEN = "full-token";
const TERMINAL_TOKEN = "terminal-token";
const THREAD_ID = "thread-1" as SessionId;
const WORKER_ROLE = `---
name: worker
defaults:
  harness: pi-bare
  model: m
serverTools:
  gigachad: [alpha, beta]
---
You work.`;

const cleanups: (() => unknown)[] = [];

afterEach(async () => {
  for (const cleanup of cleanups.splice(0).reverse()) await cleanup();
  await cleanUpTerminals();
});

function echoTool(name: string): Tool {
  return {
    name,
    description: `The ${name} tool`,
    inputSchema: { type: "object" },
    call: async () => ({ text: `${name} ran` }),
  };
}

/** An engine whose `createSession` records the definition it got; it knows one session, THREAD_ID, which only reads. */
function fakeEngine(definitions: AgentDefinition[]): Engine {
  return {
    createSession: async (input: { agent: AgentDefinition }) => {
      definitions.push(input.agent);
      return { id: THREAD_ID };
    },
    getSession: async (id: SessionId) => {
      if (id !== THREAD_ID) throw new EngineError("not_found", `no session ${id}`);
      return { id, workspace: "/git/frog", isReadOnly: true };
    },
    deleteSession: async () => undefined,
    close: async () => undefined,
  } as unknown as Engine;
}

type BackendRequest = { path: string; authorization: string | null; body: Json };

/** A backend answering every internal route with `status` and reporting each request it got; port 0 takes a free one. */
function fakeBackend(onRequest: (request: BackendRequest) => void = () => undefined, status = 204, port = 0): string {
  const server = Bun.serve({
    hostname: "127.0.0.1",
    port,
    async fetch(request) {
      const body = (await request.json()) as Json;
      onRequest({ path: new URL(request.url).pathname, authorization: request.headers.get("authorization"), body });
      return new Response(null, { status });
    },
  });
  cleanups.push(() => server.stop(true));
  return `http://127.0.0.1:${server.port}`;
}

/** A loopback port nothing listens on. */
async function closedPort(): Promise<number> {
  const server = Bun.serve({ hostname: "127.0.0.1", port: 0, fetch: () => new Response() });
  const port = server.port!;
  await server.stop(true);
  return port;
}

type Setup = { bridge: EngineBridge; host: ToolHost; deps: ToolDeps; definitions: AgentDefinition[]; address: string };

async function setUp(backendUrl = "http://127.0.0.1:9", factories: ToolFactory[] = []): Promise<Setup> {
  const rolesDirectory = temporaryFolder();
  writeFileSync(join(rolesDirectory, "worker.role.md"), WORKER_ROLE);
  const definitions: AgentDefinition[] = [];
  const bridge = createEngineBridge({ connect: async () => fakeEngine(definitions), rolesDirectory, globalPlaceFile: null });
  let deps: ToolDeps | undefined;
  const host = await startToolHost({
    engine: bridge.connection,
    backendToken: BACKEND_TOKEN,
    backendUrl,
    factories: [
      (given) => {
        deps = given;
        return [echoTool("alpha"), echoTool("beta"), echoTool("gamma")];
      },
      ...factories,
    ],
    port: 0,
    statePath: join(temporaryFolder(), "tool-server.json"),
    fixedToken: TERMINAL_TOKEN,
    rolesDirectory,
  });
  bridge.serveTools(host, { records: NO_RECORDS });
  cleanups.push(() => bridge.close(), () => host.close());
  const server: Server<undefined> = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    async fetch(request) {
      const url = new URL(request.url);
      return (await bridge.handle(request, url)) ?? (await host.handle(request, url)) ?? new Response("not found", { status: 404 });
    },
  });
  cleanups.push(() => server.stop(true));
  return { bridge, host, deps: deps!, definitions, address: `http://127.0.0.1:${server.port}` };
}

async function engineCall(address: string, method: string, args: Json[]): Promise<Response> {
  return fetch(`${address}/engine/call`, { method: "POST", body: JSON.stringify({ method, args }) });
}

/** A client with the tool access a new worker thread was given. */
async function connectWorkerThread({ address, definitions }: Setup): Promise<ToolClient> {
  const response = await engineCall(address, "createSession", [{ role: "worker", workspace: "/tmp" }]);
  expect(response.status).toBe(200);
  return connectMcpServer(definitions[0]!.mcpServers.find((server) => server.name === "gigachad")!);
}

const toolNames = async (client: ToolClient) => (await client.listTools()).map((tool) => tool.name).sort();

test("a role's thread sees exactly its listed tools, is refused others and loses them on deleteSession", async () => {
  const setup = await setUp();
  const thread = await connectWorkerThread(setup);

  expect(await toolNames(thread)).toEqual(["alpha", "beta"]);
  expect((await thread.callTool("gamma")).isError).toBe(true);

  expect((await engineCall(setup.address, "deleteSession", [THREAD_ID])).status).toBe(200);
  await expect(thread.listTools()).rejects.toThrow("HTTP 401");
});

test("terminal Pi's token reaches every tool but those only the app can show", async () => {
  const writesPath = join(temporaryFolder(), "writes.json");
  const setup = await setUp(undefined, [(deps) => createZettelkastenTools(deps, writesPath), sessionLogTools]);
  expect([...setup.host.server.toolNames]).toEqual(expect.arrayContaining(["session_log", "zettelkasten_search"]));
  const terminal = await connectTerminal(setup.host.server, TERMINAL_TOKEN, "terminal-pi" as SessionId);

  expect(await toolNames(terminal)).toEqual(["alpha", "beta", "gamma", "intercom"]);
});

test("role: null gets no tool server entry", async () => {
  const setup = await setUp();
  const response = await engineCall(setup.address, "createSession", [{ role: null, harness: "pi-bare", model: "m", workspace: "/tmp" }]);
  expect(response.status).toBe(200);
  expect(setup.definitions[0]!.mcpServers).toEqual([]);
});

test("a tool learns from the engine that a session only reads; one the engine does not know is writable", async () => {
  const { deps } = await setUp();
  expect(await deps.isReadOnlySession(THREAD_ID)).toBe(true);
  expect(await deps.isReadOnlySession("terminal-pi" as SessionId)).toBe(false);
});

test("a UI-only part a tool publishes reaches the backend with a fresh call id and genai-host's token", async () => {
  const received = Promise.withResolvers<BackendRequest>();
  const { deps } = await setUp(fakeBackend(received.resolve));
  const part = { session: THREAD_ID, role: "worker", tool: "alpha", at: new Date().toISOString(), content: { lines: ["long output"] } };

  await deps.publishUiPart(part);

  const request = await received.promise;
  expect(request.path).toBe(`/api/internal/tools/threads/${THREAD_ID}/ui-parts`);
  expect(request.authorization).toBe(`Bearer ${BACKEND_TOKEN}`);
  expect(request.body).toEqual({ ...part, callId: expect.stringMatching(/^alpha-./) });
});

test.each([
  {
    label: "status line",
    report: ({ deps }: Setup) => deps.status(THREAD_ID, "agent-proc", "1 running"),
    item: { type: "status", key: "agent-proc", text: "1 running" },
  },
  {
    label: "notice",
    report: ({ host }: Setup) => host.server.notice(THREAD_ID, { level: "warning", text: "disk almost full" }),
    item: { type: "notice", level: "warning", text: "disk almost full" },
  },
])("a tool's $label reaches the backend's thread items route verbatim, origin included", async ({ report, item }) => {
  const received = Promise.withResolvers<BackendRequest>();
  const setup = await setUp(fakeBackend(received.resolve));

  report(setup);

  const request = await received.promise;
  expect(request.path).toBe(`/api/internal/tools/threads/${THREAD_ID}/items`);
  expect(request.authorization).toBe(`Bearer ${BACKEND_TOKEN}`);
  expect(request.body).toMatchObject({
    at: expect.any(String),
    item: { ...item, origin: { kind: "toolServer", server: "gigachad" } },
  });
});

test("a thread item for a session the backend does not know is dropped without a log line", async () => {
  const received = Promise.withResolvers<BackendRequest>();
  const setup = await setUp(fakeBackend(received.resolve, 404));
  const errors: unknown[][] = [];
  const consoleError = spyOn(console, "error").mockImplementation((...args) => void errors.push(args));
  cleanups.push(() => consoleError.mockRestore());

  setup.deps.status(THREAD_ID, "agent-proc", "1 running");
  await received.promise;
  await Bun.sleep(50);

  expect(errors).toEqual([]);
});

test("publishes refused by a restarting backend arrive once it listens, only the newest status of a key; a lookup fails at once", async () => {
  const port = await closedPort();
  const { deps } = await setUp(`http://127.0.0.1:${port}`);

  deps.status(THREAD_ID, "agent-proc", "2 running");
  await deps.publishUiPart({ session: THREAD_ID, role: "worker", tool: "terminal", at: new Date().toISOString(), content: "exit output" });
  deps.status(THREAD_ID, "agent-proc", "1 running");
  await expect(deps.requestBackend("GET", `/threads/${THREAD_ID}/widgets/chart`)).rejects.toMatchObject({ code: "ECONNREFUSED" });

  const received: Json[] = [];
  const bothArrived = Promise.withResolvers<void>();
  fakeBackend(({ body }) => {
    received.push(body);
    if (received.length === 2) bothArrived.resolve();
  }, 204, port);
  await bothArrived.promise;

  expect(received).toMatchObject([
    { tool: "terminal", content: "exit output" },
    { item: { type: "status", key: "agent-proc", text: "1 running" } },
  ]);
});

test("a value answered through PUT /tools/secret-values resolves by its handle in its thread only", async () => {
  const setup = await setUp(fakeBackend(undefined, 404));
  const answer = { threadId: THREAD_ID, value: "s3cret" };
  const response = await fetch(`${setup.address}/tools/secret-values/request-1`, { method: "PUT", body: JSON.stringify(answer) });
  expect(response.status).toBe(204);

  expect(await setup.deps.secrets.resolve(THREAD_ID, "worker", "request-1")).toBe("s3cret");
  const otherThread = setup.deps.secrets.resolve("thread-2" as SessionId, "worker", "request-1");
  await expect(otherThread).rejects.toThrow("no secret request of this thread has that handle");
});

test("a tool reaches no secret route through requestBackend, however the path is written", async () => {
  const requests: BackendRequest[] = [];
  const { deps } = await setUp(fakeBackend((request) => void requests.push(request)));
  for (const path of ["/secrets/resolve", "/threads/../secrets/resolve", "/%73ecrets/resolve"]) {
    await expect(deps.requestBackend("POST", path, { body: { name: "A_KEY" } })).rejects.toThrow("ToolDeps.secrets");
  }
  expect(requests).toEqual([]);
});

describe("the intercom's state", () => {
  const SENDER = "sender" as SessionId;
  const RECIPIENT = "recipient" as SessionId;
  const TERMINAL = "terminal-pi" as SessionId;
  const FIXED_TOKEN = "terminal-token";

  async function startHostIn(folder: string, engine: FakeSessionEngine, connection: ToolHostOptions["engine"] = engine.asEngine()): Promise<ToolHost> {
    const host = await startToolHost({
      engine: connection,
      backendToken: BACKEND_TOKEN,
      backendUrl: "http://127.0.0.1:9",
      factories: [],
      port: 0,
      statePath: join(folder, "tool-server.json"),
      fixedToken: FIXED_TOKEN,
      rolesDirectory: folder,
    });
    cleanups.push(() => host.close());
    return host;
  }

  type OfferedMessage = { id: string; text: string };

  /** The first pool message on a new event stream of `TERMINAL`. */
  async function offeredMessage(host: ToolHost): Promise<OfferedMessage> {
    const response = await fetch(`${host.server.url}/sessions/${TERMINAL}/events`, { headers: { Authorization: `Bearer ${FIXED_TOKEN}` } });
    return firstStreamMessage<OfferedMessage>(response);
  }

  async function confirm(host: ToolHost, { id }: OfferedMessage): Promise<number> {
    const url = `${host.server.url}/sessions/${TERMINAL}/messages/${id}/confirm`;
    return (await fetch(url, { method: "POST", headers: { Authorization: `Bearer ${FIXED_TOKEN}` } })).status;
  }

  /** Leaves a message for RECIPIENT stored in `folder`, by a host that closed again. */
  async function storeMessage(folder: string, engine: FakeSessionEngine): Promise<void> {
    const host = await startHostIn(folder, engine);
    const sender = await connectSession(host.server, SENDER);
    await connectSession(host.server, RECIPIENT);
    engine.unreachable.add(RECIPIENT);
    await sender.callTool("intercom", { action: "send", to: RECIPIENT, message: "Rebase first" });
    await host.close();
    engine.unreachable.clear();
    expect(engine.textsTo(RECIPIENT)).toEqual([]);
  }

  test("reaches a thread only once its setup could be refreshed, however late the bridge gets the tool server", async () => {
    const folder = temporaryFolder();
    const engine = new FakeSessionEngine(fakeSession(SENDER), fakeSession(RECIPIENT));
    await storeMessage(folder, engine);

    const bridge = createEngineBridge({ connect: async () => engine.asEngine(), rolesDirectory: folder, globalPlaceFile: null });
    const host = await startHostIn(folder, engine, bridge.connection);
    await Bun.sleep(50);
    expect(engine.textsTo(RECIPIENT)).toEqual([]);

    const textsAtRefresh: string[][] = [];
    const threadConfig = async () => {
      textsAtRefresh.push(engine.textsTo(RECIPIENT));
      return { role: "unknown", deviations: {} };
    };
    const consoleError = spyOn(console, "error").mockImplementation(() => undefined);
    cleanups.push(() => consoleError.mockRestore());
    bridge.serveTools(host, { records: { ...NO_RECORDS, threadConfig } });

    expect(await waitFor("the message", () => engine.textsTo(RECIPIENT)[0])).toContain("Rebase first");
    expect(textsAtRefresh).toEqual([[]]);
  });

  test("lets a host close that the bridge never served, and stays stored", async () => {
    const folder = temporaryFolder();
    const engine = new FakeSessionEngine(fakeSession(SENDER), fakeSession(RECIPIENT));
    await storeMessage(folder, engine);
    const bridge = createEngineBridge({ connect: async () => engine.asEngine(), rolesDirectory: folder, globalPlaceFile: null });
    const host = await startHostIn(folder, engine, bridge.connection);
    await Bun.sleep(50);

    await host.close();
    expect(engine.textsTo(RECIPIENT)).toEqual([]);
  });

  test("brings an engine session its message after a restart", async () => {
    const folder = temporaryFolder();
    const engine = new FakeSessionEngine(fakeSession(SENDER), fakeSession(RECIPIENT));
    await storeMessage(folder, engine);

    await startHostIn(folder, engine);

    const text = await waitFor("the message", () => engine.textsTo(RECIPIENT)[0]);
    expect(text).toContain("Rebase first");
  });

  test("brings a terminal caller its message after a restart, again until confirmed", async () => {
    const folder = temporaryFolder();
    const engine = new FakeSessionEngine(fakeSession(SENDER));
    const firstHost = await startHostIn(folder, engine);
    const terminal = await connectTerminal(firstHost.server, FIXED_TOKEN, TERMINAL);
    await terminal.callTool("intercom", { action: "list" });
    const sender = await connectSession(firstHost.server, SENDER);
    await sender.callTool("intercom", { action: "send", to: TERMINAL, message: "Rebase first" });
    await sender.callTool("intercom", { action: "send", to: TERMINAL, message: "Then push" });
    await firstHost.close();

    const host = await startHostIn(folder, engine);
    const message = await offeredMessage(host);
    expect(message.text).toContain("Rebase first");
    expect(await offeredMessage(host)).toEqual(message);
    expect(await confirm(host, message)).toBe(204);
    expect((await offeredMessage(host)).text).toContain("Then push");
    expect(engine.textsTo(SENDER)).toEqual([]);
  });

  test.each(["intercom-messages.sqlite", "intercom-callers.json"])("fails the start when %s cannot be read", async (file) => {
    const folder = temporaryFolder();
    writeFileSync(join(folder, file), "[no state of the intercom]");
    await expect(startHostIn(folder, new FakeSessionEngine())).rejects.toThrow();
  });
});

/** Browser sessions over an agent-browser that only keeps the names of its running browsers. */
function fakeBrowsers() {
  const runningNames = new Set<string>();
  const runner: BrowserCommandRunner = async (args) => {
    const answer = (stdout: string) => ({ stdout, stderr: "", exitCode: 0 });
    if (args[0] === "--version") return answer("agent-browser 0.45.1\n");
    if (args.join(" ") === "--json session list") return answer(JSON.stringify({ success: true, data: { sessions: [...runningNames] } }));
    const name = args[args.indexOf("--session") + 1]!;
    if (args.at(-1) === "close") runningNames.delete(name);
    else runningNames.add(name);
    return answer(JSON.stringify({ success: true, data: {} }));
  };
  return { runningNames, browsers: createBrowserSessions({ runner, profileRoot: temporaryFolder() }) };
}

describe("the browser and terminals of a session", () => {
  /** A host over TEST_SESSION's running browser and process, both this test's own. */
  async function hostWithRunningSession(hasUserScope: boolean) {
    const { runningNames, browsers } = fakeBrowsers();
    const { options, workspace } = await temporaryTerminalOptions();
    const setup = await setUp(fakeBackend(), [
      (deps) => registerBrowserTools(deps, browsers, hasUserScope),
      (deps) => registerProcessTools(deps, options, hasUserScope),
    ]);
    await browsers.run(TEST_SESSION, ["open", "example.com"], { isAction: true });
    const session = await connectSession(setup.host.server, TEST_SESSION);
    await session.callTool("terminal", { op: "start", name: "nap", command: "sleep 600", cwd: workspace });
    const isBrowserRunning = () => runningNames.size > 0;
    const isTerminalRunning = async () => (await runningTerminal(TEST_SESSION, options.tmuxSocketPath)) !== null;
    expect([isBrowserRunning(), await isTerminalRunning()]).toEqual([true, true]);
    return { ...setup, isBrowserRunning, isTerminalRunning };
  }

  test("end when the session is deleted", async () => {
    const { address, isBrowserRunning, isTerminalRunning } = await hostWithRunningSession(true);
    expect((await engineCall(address, "deleteSession", [TEST_SESSION])).status).toBe(200);
    await waitFor("the end of browser and terminal", async () => (!isBrowserRunning() && !(await isTerminalRunning())) || undefined);
  });

  test.each([
    { hasUserScope: false, isRunningAfterwards: false },
    { hasUserScope: true, isRunningAfterwards: true },
  ])("with user scope $hasUserScope, still run after the host closed: $isRunningAfterwards", async ({ hasUserScope, isRunningAfterwards }) => {
    const { host, isBrowserRunning, isTerminalRunning } = await hostWithRunningSession(hasUserScope);
    await host.close();
    expect([isBrowserRunning(), await isTerminalRunning()]).toEqual([isRunningAfterwards, isRunningAfterwards]);
  });
});

describe("the hooks of a tool factory", () => {
  /** A host whose first factory's hooks all reject and whose second one's record what they were run for. */
  async function hostWithHooks() {
    const consoleError = spyOn(console, "error").mockImplementation(() => undefined);
    cleanups.push(() => consoleError.mockRestore());
    const runs: string[] = [];
    const register = (run: (occasion: string) => Promise<void>) => ({ lifecycle }: { lifecycle: ToolLifecycle }) => {
      lifecycle.onStarted(() => run("started"));
      lifecycle.onSessionDeleted((session) => run(`deleted ${session}`));
      lifecycle.onClose(() => run("closed"));
      return [];
    };
    const failing = register(async (occasion) => Promise.reject(new Error(occasion)));
    const recording = register(async (occasion) => void runs.push(occasion));
    const setup = await setUp(undefined, [failing, recording]);
    return { ...setup, runs, consoleError };
  }

  test("run at the start, for a deleted session and at close, though another's reject", async () => {
    const { address, host, runs, consoleError } = await hostWithHooks();
    expect((await engineCall(address, "deleteSession", [THREAD_ID])).status).toBe(200);
    await waitFor("the hook of the deleted session", () => runs[1]);
    await host.close();

    expect(runs).toEqual(["started", `deleted ${THREAD_ID}`, "closed"]);
    expect(consoleError).toHaveBeenCalledTimes(3);
  });
});

test("a chat lists and calls the chat tools alone, under the chat it names, and gets their structured result", async () => {
  const sessions: SessionId[] = [];
  const plot: Tool = {
    ...echoTool("show_plot"),
    call: async (_input, { session, role }) => {
      sessions.push(session);
      return { text: "shown", structured: { role } };
    },
  };
  const host = await startToolHost({
    engine: fakeEngine([]),
    backendToken: BACKEND_TOKEN,
    backendUrl: "http://127.0.0.1:9",
    factories: [() => [plot, echoTool("web_search"), echoTool("memory_read"), echoTool("terminal"), echoTool("list_secrets")]],
    port: 0,
    statePath: join(temporaryFolder(), "tool-server.json"),
    fixedToken: TERMINAL_TOKEN,
  });
  cleanups.push(() => host.close());
  const send = async (method: string, params: Json, hostAccess: Record<string, string> = {}): Promise<string> => {
    const url = new URL("http://genai-host/tools/chat");
    const request = new Request(url, {
      method: "POST",
      headers: { "Harness-Bridge-Session": "chat-7", ...hostAccess },
      body: JSON.stringify({ jsonrpc: "2.0", id: 1, method, params }),
    });
    const response = await host.handle(request, url);
    return response!.text();
  };

  const listed = await send("tools/list", {});
  const shown = await send("tools/call", { name: "show_plot", arguments: {} });
  const refused = await send("tools/call", { name: "terminal", arguments: {} });

  const memoryCall = { name: "memory_read", arguments: {} };
  const withAccess = { "Gigachad-Host-Access": "1" };
  const namesIn = (answer: string) => [...answer.matchAll(/"name":"(\w+)"/g)].map(([, name]) => name);

  expect(namesIn(listed)).toEqual(["show_plot", "web_search"]);
  expect(await send("tools/call", memoryCall)).toContain("Tool memory_read is not available to this caller");
  expect(namesIn(await send("tools/list", {}, withAccess))).toEqual(["show_plot", "web_search", "memory_read"]);
  expect(await send("tools/call", memoryCall, withAccess)).not.toContain("not available");
  expect(await send("tools/call", { name: "terminal", arguments: {} }, withAccess)).toContain("not available to this caller");
  expect(shown).toContain('"structuredContent":{"role":"chat"}');
  expect(sessions).toEqual(["chat-7" as SessionId]);
  expect(refused).toContain("Tool terminal is not available to this caller");
});

/** A host whose thread in `workspace` started one subagent that runs until it is interrupted. */
async function hostWithRunningSubagent(workspace: string) {
  const turnEnded = Promise.withResolvers<{ status: "interrupted" }>();
  const deleted: SessionId[] = [];
  const engine = {
    getSession: async (id: SessionId) => ({ id, workspace, harness: "pi-bare", model: "m", thinking: null, isReadOnly: false }),
    createSession: async () => ({ id: "child" }),
    sendOnce: async () => ({ turn: "turn", isRepeat: false }),
    sentTurn: async () => "turn",
    awaitTurn: () => turnEnded.promise,
    interrupt: async () => turnEnded.resolve({ status: "interrupted" }),
    deleteSession: async (id: SessionId) => void deleted.push(id),
  } as unknown as Engine;
  const host = await startToolHost({
    engine, backendToken: BACKEND_TOKEN, factories: [], port: 0, statePath: join(temporaryFolder(), "tool-server.json"), fixedToken: TERMINAL_TOKEN,
  });
  cleanups.push(() => host.close());
  const client = await connectSession(host.server, THREAD_ID, "coding");
  await client.callTool("spawn_subagent", { title: "Look", task: "look" });
  const states = async () => {
    const url = new URL(`http://host/tools/subagents?session=${THREAD_ID}`);
    return ((await (await host.handle(new Request(url), url))!.json()) as { state: string }[]).map(({ state }) => state);
  };
  return { host, states, deleted, turnEnded: turnEnded.promise };
}

test("archiving a thread cancels its running subagents and keeps them listed", async () => {
  const { host, states, deleted, turnEnded } = await hostWithRunningSubagent(temporaryFolder());
  expect(await states()).toEqual(["running"]);

  host.sessionArchived(THREAD_ID);
  await turnEnded;
  expect(await states()).toEqual(["cancelled"]);
  expect(deleted).toEqual([]);
});

test("deleting a thread stops and removes its subagents", async () => {
  const { host, states, deleted, turnEnded } = await hostWithRunningSubagent(temporaryFolder());

  host.sessionDeleted(THREAD_ID);
  await turnEnded;
  await waitFor("the removal", async () => (await states()).length === 0);
  expect(deleted).toEqual(["child" as SessionId]);
});

test("a subagent starts in a project whose place lists gigachad's own tools", async () => {
  const workspace = temporaryFolder();
  mkdirSync(join(workspace, ".agents"));
  writeFileSync(join(workspace, ".agents", "place.md"), "---\nserverTools:\n  gigachad: [zettelkasten_search]\n---\n");
  // A place file counts as committed on the default branch
  await $`git init --quiet -b main && git add . && git -c user.name=Test -c user.email=test@example.org commit --quiet -m place`.cwd(workspace);

  const { states } = await hostWithRunningSubagent(workspace);
  expect(await states()).toEqual(["running"]);
});
