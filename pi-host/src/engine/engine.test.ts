/**
 * The engine bridge's routes (contract engine-host-api) over a fake `Engine` in place of the Pi engine, served by a
 * bare `Bun.serve` wired like `server.ts`: calls, error statuses, role threads (contract thread-config: places resolved
 * from role and global place files in temp folders, no project), the events socket and images.
 */
import { afterEach, expect, test } from "bun:test";
import type { Server } from "bun";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import { EngineError, type Engine, type EngineEvent, type ErrorCode, type HarnessId, type SessionId } from "harness-bridge";
import { createEngineBridge, EVENTS_PATH, type EngineBridge, type EngineSocketData } from "./index.ts";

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

/** A bridge over a fake engine, reading roles from `rolesDirectory` and the global place file `globalPlaceFile` (none by default). */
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

test("the connection passes setAgent and injectContext to the engine; /engine/call refuses both", async () => {
  const calls: Call[] = [];
  const recording = (method: string) => async (...args: unknown[]) => void calls.push({ method, args });
  const engine = fakeEngine(calls, new FakeEventStream(), { setAgent: recording("setAgent"), injectContext: recording("injectContext") });
  const bridge = createEngineBridge({ connect: async () => engine });
  const address = serve(bridge);
  const agent = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
  const context = { text: "t", summary: "s", outcome: "success", source: { kind: "process", name: "build" }, react: true } as const;

  await bridge.connection.setAgent("session-1" as SessionId, agent);
  await bridge.connection.injectContext("session-1" as SessionId, context);
  const refused = await Promise.all(
    ["setAgent", "injectContext"].map((method) =>
      fetch(`http://${address}/engine/call`, { method: "POST", body: JSON.stringify({ method, args: ["session-1"] }) }),
    ),
  );

  expect(calls).toEqual([
    { method: "setAgent", args: ["session-1", agent] },
    { method: "injectContext", args: ["session-1", context] },
  ]);
  expect(refused.map((response) => response.status)).toEqual([400, 400]);
});

test("the engine reconnects after it failed unavailable", async () => {
  let connects = 0;
  const calls: Call[] = [];
  const failing = fakeEngine(calls, new FakeEventStream(), { interrupt: async () => Promise.reject(new EngineError("unavailable", "down")) });
  const healthy = fakeEngine(calls, new FakeEventStream());
  const address = serve(createEngineBridge({ connect: async () => (++connects === 1 ? failing : healthy) }));
  const interrupt = () => fetch(`http://${address}/engine/call`, { method: "POST", body: JSON.stringify({ method: "interrupt", args: ["s"] }) });

  expect((await interrupt()).status).toBe(503);
  expect((await interrupt()).status).toBe(200);
  expect(connects).toBe(2);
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
