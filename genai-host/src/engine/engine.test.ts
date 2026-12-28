import { afterEach, expect, spyOn, test } from "bun:test";
import type { Server } from "bun";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import { EngineError, type Engine, type EngineEvent, type ErrorCode, type HarnessId, type SessionId } from "harness-bridge";
import * as piEngine from "harness-bridge/pi";
import type { RunningToolServer } from "harness-bridge/tools";
import { createPreviewPin } from "../gateway/previewModel.ts";
import { createEngineBridge, EVENTS_PATH, type EngineBridge, type EngineSocketData } from "./index.ts";
import type { FactoryGrants } from "./factoryGrants.ts";
import { configVersionStore, type ThreadRecords } from "./threadSetup.ts";

/** An event stream the test feeds; `isEnded` turns true once the bridge ends the iteration. */
class FakeEventStream implements AsyncIterator<EngineEvent> {
  isEnded = false;
  failure: EngineError | undefined;
  private readonly queued: EngineEvent[] = [];
  private waiting: ((result: IteratorResult<EngineEvent>) => void) | undefined;
  private failWaiting: ((error: unknown) => void) | undefined;

  push(event: EngineEvent): void {
    if (this.waiting) this.settle().resolve({ value: event, done: false });
    else this.queued.push(event);
  }

  fail(error: EngineError): void {
    if (this.failWaiting) this.settle().reject(error);
    else this.failure = error;
  }

  next(): Promise<IteratorResult<EngineEvent>> {
    const event = this.queued.shift();
    if (event) return Promise.resolve({ value: event, done: false });
    if (this.failure) return Promise.reject(this.failure);
    if (this.isEnded) return Promise.resolve({ value: undefined, done: true });
    return new Promise((resolve, reject) => {
      this.waiting = resolve;
      this.failWaiting = reject;
    });
  }

  return(): Promise<IteratorResult<EngineEvent>> {
    this.isEnded = true;
    this.waiting?.({ value: undefined, done: true });
    return Promise.resolve({ value: undefined, done: true });
  }

  private settle(): { resolve: (result: IteratorResult<EngineEvent>) => void; reject: (error: unknown) => void } {
    const settled = { resolve: this.waiting!, reject: this.failWaiting! };
    this.waiting = undefined;
    this.failWaiting = undefined;
    return settled;
  }
}

type Call = { method: string; args: unknown[] };

function fakeEngine(calls: Call[], stream: FakeEventStream, overrides: Partial<Record<string, (...args: unknown[]) => unknown>> = {}): Engine {
  const recording = (method: string, answer: unknown) => async (...args: unknown[]) => {
    calls.push({ method, args });
    return answer;
  };
  return {
    capabilities: new Set(["steer"]),
    harnesses: recording("harnesses", [{ id: "pi-bare", label: "Pi", capabilities: new Set(["steer", "queue"]), models: [] }]),
    send: recording("send", "turn-1"),
    createSession: recording("createSession", { id: "session-1" }),
    interrupt: recording("interrupt", undefined),
    image: async () => new Uint8Array([1, 2, 3]),
    events: (scope: unknown, from: unknown) => {
      calls.push({ method: "events", args: [scope, from] });
      return { [Symbol.asyncIterator]: () => stream };
    },
    close: async () => undefined,
    ...overrides,
  } as unknown as Engine;
}

let server: Server<EngineSocketData> | undefined;
const temporaryFolders: string[] = [];

afterEach(() => {
  server?.stop(true);
  server = undefined;
  for (const folder of temporaryFolders.splice(0)) rmSync(folder, { recursive: true, force: true });
});

function temporaryFolder(): string {
  const folder = mkdtempSync(join(tmpdir(), "engine-roles-"));
  temporaryFolders.push(folder);
  return folder;
}

/** A roles folder holding `files` (`<name>.role.md` -> content) and a role-relative `guide.md`. */
function rolesFolder(files: Record<string, string>): string {
  const folder = temporaryFolder();
  writeFileSync(join(folder, "guide.md"), "guide");
  for (const [name, content] of Object.entries(files)) writeFileSync(join(folder, name), content);
  return folder;
}

const CODING_ROLE = `---
name: coding
defaults:
  harness: pi-bare
  model: m
tools: [read, bash]
skills:
  - skills/review
contextFiles:
  - role:guide.md
harness:
  pi-bare:
    extensions:
      - ../extensions/gateway.ts
      - ~/.pi/agent/extensions/worktree.ts
      - /absolute/fold.ts
  claude-bare:
    setting: true
---
You code.`;

function serve(bridge: EngineBridge): string {
  server = Bun.serve<EngineSocketData>({
    hostname: "127.0.0.1",
    port: 0,
    async fetch(request, current) {
      const url = new URL(request.url);
      if (url.pathname === EVENTS_PATH) return bridge.upgrade(request, url, current);
      return (await bridge.handle(request, url)) ?? new Response("not found", { status: 404 });
    },
    websocket: bridge.websocket,
  });
  return `127.0.0.1:${server.port}`;
}

function startBridge(
  overrides?: Partial<Record<string, (...args: unknown[]) => unknown>>,
  rolesDirectory?: string,
  globalPlaceFile: string | null = null,
) {
  const calls: Call[] = [];
  const stream = new FakeEventStream();
  const connect = async () => fakeEngine(calls, stream, overrides);
  const address = serve(createEngineBridge({ connect, rolesDirectory, globalPlaceFile }));
  const call = (method: string, args: unknown[]) =>
    fetch(`http://${address}/engine/call`, { method: "POST", body: JSON.stringify({ method, args }) });
  return { calls, stream, address, call };
}

/** The frames a socket receives until it closes. */
function collectFrames(socket: WebSocket): { frames: unknown[]; closed: Promise<void> } {
  const frames: unknown[] = [];
  const closed = new Promise<void>((resolve) => socket.addEventListener("close", () => resolve()));
  socket.addEventListener("message", (message) => frames.push(JSON.parse(String(message.data))));
  return { frames, closed };
}

async function opened(socket: WebSocket): Promise<void> {
  await new Promise((resolve) => socket.addEventListener("open", resolve));
}

function eventsCalls(calls: Call[]): Call[] {
  return calls.filter((recorded) => recorded.method === "events");
}

async function until(condition: () => boolean): Promise<void> {
  while (!condition()) await Bun.sleep(5);
}

function event(cursor: string): EngineEvent {
  return { cursor, session: "session-1", at: "2025-01-01T00:00:00Z", type: "turn.started", turn: "turn-1" } as unknown as EngineEvent;
}

test("a call reaches the named method with decoded arguments and answers its JSON result", async () => {
  const { calls, call } = startBridge();
  const message = [{ type: "text", text: "hi" }, { type: "image", mimeType: "image/png", data: Buffer.from([7, 8]).toString("base64") }];

  const sent = await call("send", ["session-1", { message, delivery: "steer" }]);
  const created = await call("createSession", [{ role: null, harness: "pi-bare", model: "m", workspace: "/w" }]);
  const harnesses = await call("harnesses", []);
  const interrupted = await call("interrupt", ["session-1"]);

  expect(await sent.json()).toEqual({ result: "turn-1" });
  expect(calls[0]!.args).toEqual(["session-1", { message: [message[0], { type: "image", mimeType: "image/png", data: new Uint8Array([7, 8]) }], delivery: "steer" }]);
  expect(await created.json()).toEqual({ result: { id: "session-1" } });
  expect(calls[1]!.args).toEqual([
    { harness: "pi-bare", model: "m", workspace: "/w", agent: { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] } },
  ]);
  expect(await harnesses.json()).toEqual({ result: [{ id: "pi-bare", label: "Pi", capabilities: ["steer", "queue"], models: [] }] });
  expect(await interrupted.json()).toEqual({ result: null });
});

test("each EngineError code answers the contract's status and error body", async () => {
  const statusByCode: Record<ErrorCode, number> = {
    invalid_input: 400,
    not_found: 404,
    conflict: 409,
    unsupported: 409,
    cursor_expired: 410,
    unavailable: 503,
    outdated: 503,
    unauthorized: 502,
  };
  for (const [code, status] of Object.entries(statusByCode) as [ErrorCode, number][]) {
    const capability = code === "unsupported" ? "steer" : undefined;
    const { call } = startBridge({ interrupt: async () => Promise.reject(new EngineError(code, `failed ${code}`, capability)) });
    const response = await call("interrupt", ["session-1"]);
    expect(response.status).toBe(status);
    expect(await response.json()).toEqual({ error: { code, message: `failed ${code}`, ...(capability ? { capability } : {}) } });
    server?.stop(true);
  }
});

test("a role becomes its place's definition: extras of the resolved harness only, extensions absolute against their file", async () => {
  const roles = rolesFolder({ "coding.role.md": CODING_ROLE });
  const globalFolder = temporaryFolder();
  const globalPlaceFile = join(globalFolder, "place.md");
  writeFileSync(globalPlaceFile, "---\nharness:\n  pi-bare:\n    extensions: [./user.ts]\n---\n");
  const workspaceWithGuide = temporaryFolder();
  writeFileSync(join(workspaceWithGuide, "AGENTS.md"), "rules");
  const workspaceWithoutGuide = temporaryFolder();
  const { calls, call } = startBridge(undefined, roles, globalPlaceFile);

  const onPi = await call("createSession", [{ role: "coding", workspace: workspaceWithGuide }]);
  const onCodex = await call("createSession", [{ role: "coding", deviations: { harness: "codex-bare" }, workspace: workspaceWithoutGuide }]);

  expect(onPi.status).toBe(200);
  expect(onCodex.status).toBe(200);
  const shared = {
    systemPrompt: "You code.",
    tools: ["read", "bash"],
    mcpServers: [],
    skills: [{ name: "review", path: join(roles, "skills/review") }],
  };
  expect(calls[0]!.args[0]).toEqual({
    harness: "pi-bare",
    model: "m",
    workspace: workspaceWithGuide,
    agent: {
      ...shared,
      // No implicit workspace AGENTS.md: only a place listing `workspace:AGENTS.md` adds it
      contextFiles: [{ path: join(roles, "guide.md") }],
      extras: {
        extensions: [
          join(globalFolder, "user.ts"),
          join(roles, "../extensions/gateway.ts"),
          join(homedir(), ".pi/agent/extensions/worktree.ts"),
          "/absolute/fold.ts",
        ],
      },
    },
  });
  expect(calls[1]!.args[0]).toEqual({
    harness: "codex-bare",
    model: "m",
    workspace: workspaceWithoutGuide,
    agent: { ...shared, contextFiles: [{ path: join(roles, "guide.md") }] },
  });
});

test("a role thread starts on its place's harness, model and thinking; deviations win; a top-level model is refused", async () => {
  const thinkingRole = CODING_ROLE.replace("name: coding", "name: thinking").replace("  model: m\n", "  model: m\n  thinking: high\n");
  const roles = rolesFolder({ "coding.role.md": CODING_ROLE, "thinking.role.md": thinkingRole });
  const workspace = temporaryFolder();
  const { calls, call } = startBridge(undefined, roles);

  const responses = [
    await call("createSession", [{ role: "coding", workspace }]),
    await call("createSession", [{ role: "thinking", workspace }]),
    await call("createSession", [{ role: "thinking", deviations: { harness: "codex-bare", model: "gpt" }, workspace }]),
    await call("createSession", [{ role: "coding", model: "gpt", workspace }]),
  ];

  expect(responses.map((response) => response.status)).toEqual([200, 200, 200, 400]);
  const chosen = calls.map(({ args }) => {
    const { harness, model, thinking, agent } = args[0] as Record<string, unknown>;
    return { harness, model, thinking, hasExtras: "extras" in (agent as object) };
  });
  expect(chosen).toEqual([
    { harness: "pi-bare", model: "m", thinking: undefined, hasExtras: true },
    { harness: "pi-bare", model: "m", thinking: "high", hasExtras: true },
    { harness: "codex-bare", model: "gpt", thinking: "high", hasExtras: false },
  ]);
});

const PINNED_MODEL = "mistral/nano";

/** A bridge pinned to `pinnedModel`, which the engine lists with `thinkingLevels`; role `<level>` asks for that level. */
function startPinnedBridge(pinnedModel: string | undefined, thinkingLevels: readonly string[]) {
  server?.stop(true);
  const calls: Call[] = [];
  const models = [{ id: "m", thinkingLevels: ["medium"] }, { id: PINNED_MODEL, thinkingLevels }];
  const engine = fakeEngine(calls, new FakeEventStream(), {
    harnesses: async () => [{ id: "pi-bare", models }],
    getSession: async () => ({ id: "session-1", model: "m" }) as Awaited<ReturnType<Engine["getSession"]>>,
    setModel: async (...args) => void calls.push({ method: "setModel", args }),
  });
  const roleOf = (level: string) =>
    CODING_ROLE.replace("name: coding", `name: ${level}`).replace("  model: m\n", `  model: m\n  thinking: ${level}\n`);
  const levels = ["low", "medium", "max"];
  const rolesDirectory = rolesFolder(Object.fromEntries(levels.map((level) => [`${level}.role.md`, roleOf(level)])));
  const address = serve(createEngineBridge({ connect: async () => engine, rolesDirectory, globalPlaceFile: null, previewPin: pinnedModel ? createPreviewPin(pinnedModel) : null }));

  /** The model and thinking level the engine gets for `method` with `args`. */
  return async function reachedWith(method: string, args: unknown[]) {
    const response = await fetch(`http://${address}/engine/call`, { method: "POST", body: JSON.stringify({ method, args }) });
    expect(response.status).toBe(200);
    const { model, thinking } = calls.at(-1)!.args[method === "setModel" ? 1 : 0] as Record<string, unknown>;
    return { model, thinking };
  };
}

test.each([
  { label: "a missing level becomes the nearest", pinnedModel: PINNED_MODEL, levels: ["off", "high"], asked: "medium", reached: "high" },
  { label: "the lower of two equally near is taken", pinnedModel: PINNED_MODEL, levels: ["low", "high"], asked: "medium", reached: "low" },
  { label: "a level above all becomes the highest", pinnedModel: PINNED_MODEL, levels: ["off", "high"], asked: "max", reached: "high" },
  { label: "a supported level passes", pinnedModel: PINNED_MODEL, levels: ["off", "low"], asked: "low", reached: "low" },
  { label: "a model without levels gets none", pinnedModel: PINNED_MODEL, levels: [], asked: "medium", reached: undefined },
  { label: "without a pin the level passes", pinnedModel: undefined, levels: ["off"], asked: "max", reached: "max" },
])("thinking under a model pin: $label", async ({ pinnedModel, levels, asked, reached }) => {
  const reachedWith = startPinnedBridge(pinnedModel, levels);
  const onModel = { model: pinnedModel ?? "m", thinking: reached };

  expect(await reachedWith("createSession", [{ role: asked, workspace: temporaryFolder() }])).toEqual(onModel);
  expect(await reachedWith("setModel", ["session-1", { model: "m", thinking: asked }])).toEqual(onModel);
  expect(await reachedWith("setModel", ["session-1", { thinking: asked }])).toEqual({ model: pinnedModel, thinking: reached });
});

test("a role without defaults or role null without a harness fails invalid_input naming what is missing", async () => {
  const roles = rolesFolder({ "plain.role.md": "---\nname: plain\ntools: [read]\n---\n" });
  const { calls, call } = startBridge(undefined, roles);

  const withoutDefaults = await call("createSession", [{ role: "plain", workspace: "/w" }]);
  const nullWithoutHarness = await call("createSession", [{ role: null, model: "m", workspace: "/w" }]);

  expect(withoutDefaults.status).toBe(400);
  expect(await withoutDefaults.json()).toMatchObject({ error: { code: "invalid_input", message: expect.stringContaining("defaults") } });
  expect(nullWithoutHarness.status).toBe(400);
  expect(await nullWithoutHarness.json()).toMatchObject({ error: { code: "invalid_input", message: expect.stringContaining("harness") } });
  expect(calls).toEqual([]);
});

test("an unknown, misnamed or invalid role fails invalid_input before the engine is called", async () => {
  const roles = rolesFolder({ "broken.role.md": "---\nname: broken\ntools: [teleport]\n---\n" });
  const { calls, call } = startBridge(undefined, roles);

  for (const role of ["missing", "Bad/../name", 7, "broken"]) {
    const response = await call("createSession", [{ role, workspace: "/w" }]);
    expect(response.status).toBe(400);
    expect(await response.json()).toMatchObject({ error: { code: "invalid_input" } });
  }
  expect(calls).toEqual([]);
});

test("a definition field the harness cannot apply answers its field and harness", async () => {
  const refusal = new EngineError("unsupported", "no extras", undefined, { field: "extras", harness: "claude-bare" as HarnessId });
  const roles = rolesFolder({ "coding.role.md": CODING_ROLE });
  const { call } = startBridge({ createSession: async () => Promise.reject(refusal) }, roles);

  const response = await call("createSession", [{ role: "coding", deviations: { harness: "claude-bare" }, workspace: "/w" }]);

  expect(response.status).toBe(409);
  expect(await response.json()).toEqual({ error: { code: "unsupported", message: "no extras", field: "extras", harness: "claude-bare" } });
});

test("an unknown method answers 400", async () => {
  const { calls, call } = startBridge();
  for (const method of ["nope", "close", "events"]) {
    const response = await call(method, []);
    expect(response.status).toBe(400);
    expect(await response.json()).toMatchObject({ error: { code: "invalid_input" } });
  }
  expect(calls).toEqual([]);
});

test("the connection passes setAgent to the engine; /engine/call refuses it but takes injectContext", async () => {
  const calls: Call[] = [];
  const recording = (method: string) => async (...args: unknown[]) => void calls.push({ method, args });
  const engine = fakeEngine(calls, new FakeEventStream(), { setAgent: recording("setAgent"), injectContext: recording("injectContext") });
  const bridge = createEngineBridge({ connect: async () => engine });
  const address = serve(bridge);
  const agent = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
  const context = { text: "t", summary: "s", outcome: "success", source: { kind: "process", name: "build" }, react: true } as const;

  await bridge.connection.setAgent("session-1" as SessionId, agent);
  const call = (method: string, args: unknown[]) =>
    fetch(`http://${address}/engine/call`, { method: "POST", body: JSON.stringify({ method, args }) });
  const [injected, refused] = [await call("injectContext", ["session-1", context]), await call("setAgent", ["session-1", agent])];

  expect(calls).toEqual([
    { method: "setAgent", args: ["session-1", agent] },
    { method: "injectContext", args: ["session-1", context] },
  ]);
  expect([injected.status, refused.status]).toEqual([200, 400]);
});

test("sendOnce gets its image bytes and waits for the turn-start refresh; sentTurn passes without one", async () => {
  const calls: Call[] = [];
  const answering = (method: string, answer: unknown) => async (...args: unknown[]) => {
    calls.push({ method, args });
    return answer;
  };
  const engine = fakeEngine(calls, new FakeEventStream(), {
    sendOnce: answering("sendOnce", { turn: "turn-1", isRepeat: false }),
    sentTurn: answering("sentTurn", null),
  });
  const bridge = createEngineBridge({ connect: async () => engine });
  const threadConfig = async (thread: string) => {
    await Bun.sleep(5);
    calls.push({ method: "refresh", args: [thread] });
  };
  const toolServer = { latestGrant: () => undefined } as unknown as RunningToolServer;
  bridge.serveTools({ server: toolServer }, { records: { threadConfig, createThreadConfig: async () => true, hasPlugins: async () => false } as never });
  const address = serve(bridge);
  const call = async (method: string, ...args: unknown[]) =>
    (await fetch(`http://${address}/engine/call`, { method: "POST", body: JSON.stringify({ method, args }) })).json();
  const image = { type: "image", mimeType: "image/png" };

  const sentBefore = await call("sentTurn", "session-1", "message-1");
  const sent = await call("sendOnce", "session-1", { message: [{ ...image, data: Buffer.from([7, 8]).toString("base64") }], key: "message-1" });

  expect([sentBefore, sent]).toEqual([{ result: null }, { result: { turn: "turn-1", isRepeat: false } }]);
  expect(calls).toEqual([
    { method: "sentTurn", args: ["session-1", "message-1"] },
    { method: "refresh", args: ["session-1"] },
    { method: "sendOnce", args: ["session-1", { message: [{ ...image, data: new Uint8Array([7, 8]) }], key: "message-1" }] },
  ]);
});

const THREAD_READS = [
  "getSession", "transcript", "checkpoints", "contextUsage", "contextBreakdown", "pendingDialogs", "pendingMessages",
  "sessionUsage", "sentTurn",
];
const THREADLESS_READS = ["harnesses", "list", "search", "awaitTurn"];
const THREAD_CHANGES = [
  "send", "sendOnce", "interrupt", "archive", "pin", "setVisibility", "rename", "rewind", "setModel", "runCommand", "removeTurn", "fork", "deleteSession",
  "requireDeletable", "injectContext", "btw", "handoff", "takeBackPending", "steerPending",
];
const CONNECTION_ONLY_CHANGES = ["setAgent"];

/**
 * A bridge changing only the threads `ownThreadsFile` lists (undefined: any). `reached` names each engine method and
 * turn-start refresh (`refresh`) with its first argument; every thread `<id>` has the pending dialog `dialog-<id>`.
 */
function startOwnThreadsBridge(ownThreadsFile: string | undefined) {
  server?.stop(true);
  const reached: string[] = [];
  const answering = (method: string, answer: (thread: unknown) => unknown = () => null) => ({
    [method]: async (thread: unknown) => {
      reached.push(`${method} ${typeof thread === "string" ? thread : ""}`.trim());
      return answer(thread);
    },
  });
  const methods = [...THREAD_READS, ...THREADLESS_READS, ...THREAD_CHANGES, ...CONNECTION_ONLY_CHANGES, "answerDialog"];
  const engine = fakeEngine([], new FakeEventStream(), {
    ...Object.assign({}, ...methods.map((method) => answering(method))),
    ...answering("createSession", () => ({ id: "created" })),
    ...answering("fork", () => ({ id: "forked" })),
    ...answering("commands", () => [{ name: "compact" }]),
    ...answering("pendingDialogs", (thread) => [{ requestId: `dialog-${thread}` }]),
  });
  const bridge = createEngineBridge({ connect: async () => engine, ownThreadsFile });
  const toolServer = { revoke: async () => undefined, notice: () => undefined, latestGrant: () => undefined } as unknown as RunningToolServer;
  const threadConfig = async (thread: string) => void reached.push(`refresh ${thread}`);
  const records = { threadConfig, createThreadConfig: async () => true, hasPlugins: async () => false };
  bridge.serveTools({ server: toolServer }, { records });
  const address = serve(bridge);
  const call = (method: string, ...args: unknown[]) =>
    fetch(`http://${address}/engine/call`, { method: "POST", body: JSON.stringify({ method, args }) });
  const connection = bridge.connection as unknown as Record<string, (...args: unknown[]) => Promise<unknown>>;
  return { reached, call, connection };
}

const NO_RECORDS: ThreadRecords = {
  threadConfig: async () => undefined,
  createThreadConfig: async () => true,
  hasPlugins: async () => false,
};
const NEW_THREAD = { role: null, harness: "pi-bare", model: "m", workspace: "/w" };
const FOREIGN_THREAD_REFUSAL = {
  code: "conflict",
  message: "This thread belongs to the running app: a preview can read it but not change it. Start a new thread to try something.",
};

test("own threads: a change to a foreign thread is refused before the engine and the refresh, by call and by connection", async () => {
  const ownThreadsFile = join(temporaryFolder(), "own.json");
  const { reached, call, connection } = startOwnThreadsBridge(ownThreadsFile);

  for (const method of THREAD_CHANGES) {
    const response = await call(method, "foreign", {});
    expect([method, response.status, await response.json()]).toEqual([method, 409, { error: FOREIGN_THREAD_REFUSAL }]);
  }
  for (const method of [...THREAD_CHANGES, ...CONNECTION_ONLY_CHANGES]) {
    await expect(connection[method]!("foreign", {})).rejects.toMatchObject(FOREIGN_THREAD_REFUSAL);
  }
  expect(await (await call("commands", "foreign")).json()).toEqual({ result: [] });
  expect(await connection.commands!("foreign")).toEqual([]);

  expect(reached).toEqual([]);
});

test("own threads: reads of a foreign thread pass, by call and by connection", async () => {
  const { reached, call, connection } = startOwnThreadsBridge(join(temporaryFolder(), "own.json"));
  const reads = [...THREAD_READS, ...THREADLESS_READS];

  for (const method of reads) {
    expect([method, (await call(method, "foreign")).status]).toEqual([method, 200]);
    await connection[method]!("foreign");
  }
  expect(await connection.image!("image-1")).toEqual(new Uint8Array([1, 2, 3]));

  expect(reached).toEqual(reads.flatMap((method) => [`${method} foreign`, `${method} foreign`]));
});

test("own threads: created and forked threads accept changes, also on a new bridge over the same file, until deleted", async () => {
  const ownThreadsFile = join(temporaryFolder(), "state", "own.json");
  const first = startOwnThreadsBridge(ownThreadsFile);
  expect((await first.call("createSession", NEW_THREAD)).status).toBe(200);
  expect(JSON.parse(readFileSync(ownThreadsFile, "utf8"))).toEqual(["created"]);
  expect((await first.call("fork", "created")).status).toBe(200);

  const second = startOwnThreadsBridge(ownThreadsFile);
  for (const thread of ["created", "forked"]) {
    expect((await second.call("send", thread, { message: [] })).status).toBe(200);
    await second.connection.setAgent!(thread, {});
  }
  expect(second.reached).toEqual([
    "refresh created", "send created", "setAgent created", "refresh forked", "send forked", "setAgent forked",
  ]);
  expect(await (await second.call("commands", "created")).json()).toEqual({ result: [{ name: "compact" }] });
  expect((await second.call("requireDeletable", "created")).status).toBe(200);
  expect(second.reached.at(-1)).toBe("requireDeletable created");

  expect((await second.call("deleteSession", "created")).status).toBe(200);
  await second.connection.deleteSession!("forked");
  expect(JSON.parse(readFileSync(ownThreadsFile, "utf8"))).toEqual([]);
  expect((await second.call("send", "created", { message: [] })).status).toBe(409);
});

test.each(["the route", "the connection"])("a deletion through %s revokes the thread's tokens, forgets its version and tells the tool host", async (way) => {
  const cleanUps: string[] = [];
  const toolServer = { revoke: async (session: SessionId) => void cleanUps.push(`revoke ${session}`) } as unknown as RunningToolServer;
  const factoryGrants = { revokeSession: async (session: SessionId) => void cleanUps.push(`revoke factory ${session}`) } as unknown as FactoryGrants;
  const configVersions = { ...configVersionStore(), delete: async (session: SessionId) => void cleanUps.push(`forget ${session}`) };
  const engine = fakeEngine([], new FakeEventStream(), { deleteSession: async () => undefined });
  const bridge = createEngineBridge({ connect: async () => engine, factoryGrants, configVersions });
  bridge.serveTools({ server: toolServer, sessionDeleted: (session) => void cleanUps.push(`tell ${session}`) }, { records: NO_RECORDS });

  if (way === "the connection") await bridge.connection.deleteSession("session-1" as SessionId);
  else {
    const body = JSON.stringify({ method: "deleteSession", args: ["session-1"] });
    expect((await fetch(`http://${serve(bridge)}/engine/call`, { method: "POST", body })).status).toBe(200);
  }

  expect(cleanUps).toEqual(["revoke session-1", "revoke factory session-1", "forget session-1", "tell session-1"]);
});

test("a failing plugin lookup keeps no thread from starting nor its place from resolving: it counts as no plugins", async () => {
  const consoleError = spyOn(console, "error").mockImplementation(() => undefined);
  const role = "---\nname: coding\ndefaults:\n  harness: pi-bare\n  model: m\nserverTools:\n  gigachad: [terminal, plugin_list]\n---\nYou code.";
  const issuedTools: (readonly string[])[] = [];
  const toolServer = {
    name: "gigachad",
    toolNames: ["terminal", "plugin_list"],
    issue: ({ tools }: { tools: readonly string[] }) => {
      issuedTools.push(tools);
      return { mcpServer: { name: "gigachad", url: "http://127.0.0.1:2/mcp" }, bind: async () => undefined, revoke: async () => undefined };
    },
  } as unknown as RunningToolServer;
  const rolesDirectory = rolesFolder({ "coding.role.md": role });
  const bridge = createEngineBridge({ connect: async () => fakeEngine([], new FakeEventStream()), rolesDirectory, globalPlaceFile: null });
  const hasPlugins = async () => Promise.reject(new Error("the backend is silent"));
  bridge.serveTools({ server: toolServer }, { records: { ...NO_RECORDS, hasPlugins } });
  const address = serve(bridge);
  const post = (path: string, body: object) => fetch(`http://${address}${path}`, { method: "POST", body: JSON.stringify(body) });
  try {
    const started = await post("/engine/call", { method: "createSession", args: [{ role: "coding", workspace: rolesDirectory }] });
    const resolved = await post("/engine/resolve", { role: "coding", workspace: rolesDirectory });

    expect([started.status, resolved.status]).toEqual([200, 200]);
    expect(issuedTools).toEqual([["terminal"]]);
    expect(((await resolved.json()) as { serverTools: unknown }).serverTools).toEqual({ gigachad: ["terminal"] });
    expect(consoleError).toHaveBeenCalledTimes(2);
  } finally {
    consoleError.mockRestore();
  }
});

test("own threads: a dialog is answered only while it is pending on an own thread", async () => {
  const ownThreadsFile = join(temporaryFolder(), "own.json");
  writeFileSync(ownThreadsFile, JSON.stringify(["own"]));
  const { reached, call } = startOwnThreadsBridge(ownThreadsFile);

  const foreign = await call("answerDialog", "dialog-foreign", { confirmed: true });
  const own = await call("answerDialog", "dialog-own", { confirmed: true });

  expect([foreign.status, own.status]).toEqual([409, 200]);
  expect(reached.filter((entry) => entry.startsWith("answerDialog"))).toEqual(["answerDialog dialog-own"]);
});

test("own threads: a malformed file refuses every change, a new thread included", async () => {
  const ownThreadsFile = join(temporaryFolder(), "own.json");
  for (const content of ["", "not json", '{"own": true}', '["own", 7]']) {
    writeFileSync(ownThreadsFile, content);
    const { reached, call } = startOwnThreadsBridge(ownThreadsFile);
    const responses = [
      await call("send", "own", { message: [] }),
      await call("commands", "own"),
      await call("createSession", NEW_THREAD),
    ];
    expect([content, ...responses.map((response) => response.status)]).toEqual([content, 409, 409, 409]);
    expect(reached).toEqual([]);
    expect(readFileSync(ownThreadsFile, "utf8")).toBe(content);
  }
});

test("without the own-threads switch every call reaches the engine", async () => {
  for (const unset of [undefined, ""]) {
    const { reached, call, connection } = startOwnThreadsBridge(unset);
    const methods = [...THREAD_READS, ...THREADLESS_READS, ...THREAD_CHANGES, "commands", "answerDialog"];
    for (const method of methods) expect([method, (await call(method, "any", {})).status]).toEqual([method, 200]);
    for (const method of CONNECTION_ONLY_CHANGES) await connection[method]!("any", {});

    const engineCalls = reached.filter((entry) => !entry.startsWith("refresh"));
    expect(engineCalls).toEqual([...methods, ...CONNECTION_ONLY_CHANGES].map((method) => `${method} any`));
  }
});

test("a call failing unavailable leaves another thread's event stream open and the connection in use", async () => {
  let connects = 0;
  let closes = 0;
  const calls: Call[] = [];
  const stream = new FakeEventStream();
  const engine = fakeEngine(calls, stream, {
    interrupt: async () => Promise.reject(new EngineError("unavailable", "Pi refused the prompt")),
    close: async () => {
      closes += 1;
      stream.fail(new EngineError("unavailable", "the connection is closed"));
    },
  });
  const connect = async () => {
    connects += 1;
    return engine;
  };
  const bridge = createEngineBridge({ connect });
  const address = serve(bridge);
  const socket = new WebSocket(`ws://${address}${EVENTS_PATH}?session=session-1`);
  const { frames } = collectFrames(socket);
  await until(() => eventsCalls(calls).length > 0);

  const failed = await fetch(`http://${address}/engine/call`, {
    method: "POST",
    body: JSON.stringify({ method: "interrupt", args: ["session-2"] }),
  });
  await expect(bridge.connection.interrupt("session-2" as SessionId)).rejects.toMatchObject({ code: "unavailable" });
  stream.push(event("cursor-1"));
  await until(() => frames.length > 0);
  await bridge.connection.harnesses();
  socket.close();

  expect(failed.status).toBe(503);
  expect(frames).toEqual([event("cursor-1")]);
  expect({ connects, closes }).toEqual({ connects: 1, closes: 0 });
});

test("a burst larger than what may wait for a slow reader arrives whole and in order", async () => {
  const { stream, address } = startBridge();
  const cursors = Array.from({ length: 40 }, (_, index) => `cursor-${index}`);
  const padding = "x".repeat(1024 * 1024);
  for (const cursor of cursors) stream.push({ ...event(cursor), padding } as unknown as EngineEvent);
  const socket = new WebSocket(`ws://${address}${EVENTS_PATH}?session=session-1`);
  const { frames, closed } = collectFrames(socket);

  await Promise.race([until(() => frames.length === cursors.length), closed, Bun.sleep(5_000)]);
  socket.close();

  expect(frames.map((frame) => (frame as EngineEvent).cursor as string)).toEqual(cursors);
});

test("an event stream failing unavailable leaves another thread's stream and pending call on the same connection", async () => {
  let connects = 0;
  let closes = 0;
  const calls: Call[] = [];
  const failing = new FakeEventStream();
  const other = new FakeEventStream();
  const turn = Promise.withResolvers<string>();
  const engine = fakeEngine(calls, other, {
    events: (scope: unknown) => {
      calls.push({ method: "events", args: [scope] });
      const isFailing = (scope as { session: string }).session === "session-1";
      return { [Symbol.asyncIterator]: () => (isFailing ? failing : other) };
    },
    awaitTurn: () => turn.promise,
    close: async () => {
      closes += 1;
    },
  });
  const connect = async () => {
    connects += 1;
    return engine;
  };
  const bridge = createEngineBridge({ connect });
  const address = serve(bridge);
  const subscribe = (session: string) => collectFrames(new WebSocket(`ws://${address}${EVENTS_PATH}?session=${session}`));
  const failed = subscribe("session-1");
  const kept = subscribe("session-2");
  const pending = bridge.connection.awaitTurn("turn-1" as Parameters<Engine["awaitTurn"]>[0]);
  await until(() => eventsCalls(calls).length === 2);

  failing.fail(new EngineError("unavailable", "the store is unreadable"));
  await failed.closed;
  other.push(event("cursor-1"));
  await until(() => kept.frames.length > 0);
  turn.resolve("done");
  await bridge.connection.harnesses();

  expect(await pending).toBe("done" as never);
  expect(kept.frames).toEqual([event("cursor-1")]);
  expect({ connects, closes }).toEqual({ connects: 1, closes: 0 });
});

test("the next call connects anew after a failed connect", async () => {
  let connects = 0;
  const connect = async () => {
    connects += 1;
    if (connects === 1) throw new EngineError("unavailable", "no service runs");
    return fakeEngine([], new FakeEventStream());
  };
  const address = serve(createEngineBridge({ connect }));
  const interrupt = () => fetch(`http://${address}/engine/call`, { method: "POST", body: JSON.stringify({ method: "interrupt", args: ["s"] }) });

  expect((await interrupt()).status).toBe(503);
  expect((await interrupt()).status).toBe(200);
  expect(connects).toBe(2);
});

test("genai-host never starts or replaces the engine service, at its first connect and at a reconnect", async () => {
  const connectPi = spyOn(piEngine, "connectPi").mockRejectedValue(new EngineError("unavailable", "no service runs"));
  try {
    const address = serve(createEngineBridge());
    const listThreads = () => fetch(`http://${address}/engine/call`, { method: "POST", body: JSON.stringify({ method: "list", args: [] }) });

    expect((await listThreads()).status).toBe(503);
    expect((await listThreads()).status).toBe(503);

    const usesRunningServiceOnly = { runningServiceOnly: { waitMs: expect.any(Number) } };
    expect(connectPi.mock.calls).toEqual([[usesRunningServiceOnly], [usesRunningServiceOnly]]);
  } finally {
    connectPi.mockRestore();
  }
});

test("with GIGACHAD_ENGINE_DIR the bridge starts an engine of that folder, without it the shared one it never starts", async () => {
  const connectPi = spyOn(piEngine, "connectPi").mockRejectedValue(new EngineError("unavailable", "no service runs"));
  const engineFolder = temporaryFolder();
  const connectOptions = async (engineDirectory: string) => {
    process.env.GIGACHAD_ENGINE_DIR = engineDirectory;
    const address = serve(createEngineBridge());
    await fetch(`http://${address}/engine/call`, { method: "POST", body: JSON.stringify({ method: "list", args: [] }) });
    server?.stop(true);
    return connectPi.mock.lastCall?.[0];
  };
  try {
    const gatewayEnvironment = { PI_GATEWAY_URL: expect.stringMatching(/^http:.*\/v1$/), PI_GATEWAY_TOKEN: expect.any(String) };
    expect(await connectOptions(engineFolder)).toEqual({
      sessionsDir: join(engineFolder, "sessions"),
      stateDir: join(engineFolder, "state"),
      ownService: { environment: gatewayEnvironment },
    });
    expect(await connectOptions("")).toEqual({ runningServiceOnly: { waitMs: expect.any(Number) } });
  } finally {
    delete process.env.GIGACHAD_ENGINE_DIR;
    connectPi.mockRestore();
  }
});

test("a resuming socket starts the events from its resume frame's cursor, not before it", async () => {
  const { calls, address, call } = startBridge();
  const socket = new WebSocket(`ws://${address}${EVENTS_PATH}?session=session-1&resume=1`);
  await opened(socket);
  // A full request round trip after the open: an iteration started on open would have reached the engine by now.
  await call("interrupt", ["session-1"]);
  expect(eventsCalls(calls)).toEqual([]);

  socket.send(JSON.stringify({ type: "resume", from: "cursor-0" }));
  socket.send(JSON.stringify({ type: "resume", from: "cursor-9" }));
  await until(() => eventsCalls(calls).length > 0);
  await call("interrupt", ["session-1"]);
  socket.close();

  expect(eventsCalls(calls).map((recorded) => recorded.args)).toEqual([[{ session: "session-1" }, "cursor-0"]]);
});

test("a socket without resume=1 starts the events at once from now and ignores client frames", async () => {
  const { calls, address, call } = startBridge();
  const socket = new WebSocket(`ws://${address}${EVENTS_PATH}?all=1`);
  await opened(socket);
  socket.send(JSON.stringify({ type: "resume", from: "cursor-0" }));
  await until(() => eventsCalls(calls).length > 0);
  await call("interrupt", ["session-1"]);
  socket.close();

  expect(eventsCalls(calls).map((recorded) => recorded.args)).toEqual([[{ all: true }, undefined]]);
});

test("a from query parameter is refused at upgrade with 400", async () => {
  const { calls, address } = startBridge();
  const response = await fetch(`http://${address}${EVENTS_PATH}?session=session-1&resume=1&from=cursor-0`);

  expect(response.status).toBe(400);
  expect(await response.json()).toMatchObject({ error: { code: "invalid_input" } });
  expect(calls).toEqual([]);
});

test("an invalid first frame gets an invalid_input error frame and the socket closes", async () => {
  for (const firstFrame of ["not json", JSON.stringify({ type: "resume" }), JSON.stringify({ type: "resume", from: "" }), JSON.stringify({ type: "other", from: "c" })]) {
    const { calls, address } = startBridge();
    const socket = new WebSocket(`ws://${address}${EVENTS_PATH}?session=session-1&resume=1`);
    const { frames, closed } = collectFrames(socket);
    await opened(socket);
    socket.send(firstFrame);
    await closed;

    expect(frames).toEqual([{ type: "error", error: { code: "invalid_input", message: expect.any(String) } }]);
    expect(eventsCalls(calls)).toEqual([]);
    server?.stop(true);
  }
});

test("the events socket relays events in order and ends the iteration on close", async () => {
  const { calls, stream, address } = startBridge();
  const socket = new WebSocket(`ws://${address}${EVENTS_PATH}?session=session-1&resume=1`);
  const { frames } = collectFrames(socket);
  await opened(socket);
  socket.send(JSON.stringify({ type: "resume", from: "cursor-0" }));
  await until(() => eventsCalls(calls).length > 0);

  stream.push(event("cursor-1"));
  stream.push(event("cursor-2"));
  await until(() => frames.length === 2);
  socket.close();
  await until(() => stream.isEnded);

  expect(calls.find((recorded) => recorded.method === "events")!.args).toEqual([{ session: "session-1" }, "cursor-0"]);
  expect(frames.map((frame) => String((frame as EngineEvent).cursor))).toEqual(["cursor-1", "cursor-2"]);
});

test("the events socket sends the error frame on cursor_expired, then closes", async () => {
  const { stream, address } = startBridge();
  stream.fail(new EngineError("cursor_expired", "too old"));
  const socket = new WebSocket(`ws://${address}${EVENTS_PATH}?all=1&resume=1`);
  const { frames, closed } = collectFrames(socket);
  await opened(socket);
  socket.send(JSON.stringify({ type: "resume", from: "cursor-0" }));

  await closed;

  expect(frames).toEqual([{ type: "error", error: { code: "cursor_expired", message: "too old" } }]);
});

test("image bytes are served with the requested content type", async () => {
  const { address } = startBridge();
  const response = await fetch(`http://${address}/engine/images/image-1?mime=image/png`);

  expect(response.headers.get("content-type")).toBe("image/png");
  expect(new Uint8Array(await response.arrayBuffer())).toEqual(new Uint8Array([1, 2, 3]));
});

test("serves the user's skill library without connecting an engine", async () => {
  const skillLibrary = temporaryFolder();
  mkdirSync(join(skillLibrary, "review"));
  writeFileSync(join(skillLibrary, "review", "SKILL.md"), "---\nname: review\ndescription: Reviews\n---\nRead it.");
  const connect = async (): Promise<Engine> => {
    throw new Error("the skill library needs no engine");
  };
  const address = serve(createEngineBridge({ connect, skillLibrary }));
  const get = (path: string) => fetch(`http://${address}/engine/skills${path}`);

  expect(await (await get("")).json()).toEqual([{ name: "review", description: "Reviews" }]);
  expect(await (await get("/review")).json()).toMatchObject({ content: "Read it.", directory: join(skillLibrary, "review") });
  const unknown = await get("/absent");
  expect(unknown.status).toBe(404);
  expect(await unknown.json()).toMatchObject({ error: { code: "not_found" } });
});
