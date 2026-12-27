/**
 * `server.ts`: the event-loop watch, the log of slow engine calls (on a clock the fake engine advances), and the one websocket handler serving engine event and browser stream sockets
 * behind the full token, over a failing engine and browser sessions that never start a browser.
 * Access: what the gateway token opens and that a request with an Origin is refused, with every fake behind the routes seeing no call.
 */
import { afterEach, beforeEach, describe, expect, spyOn, test } from "bun:test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { EngineError, SignInRefused, type Engine, type SessionId } from "harness-bridge";
import { CALL_PATH, createEngineBridge, EVENTS_PATH } from "../src/engine/index.ts";
import { completionBridge } from "../src/gateway/completionBridge.ts";
import { startServer, storeClaudeAccount, watchEventLoop } from "../src/server.ts";
import { createBackendRequest } from "../src/tools/backend.ts";
import { BROWSER_STREAM_PATH, type BrowserStreamSessions } from "../src/tools/browserStream.ts";
import type { ToolHost } from "../src/tools/host.ts";

const TOKENS = { full: "full-token", gateway: "gateway-token" };

/** Sessions whose browser never starts: the route answers its status before the upstream exists. */
const idleSessions: BrowserStreamSessions = {
  streamPort: () => new Promise(() => undefined),
  runningStreamPort: () => new Promise(() => undefined),
  readPage: async () => ({ url: "about:blank", session: {} }),
  setViewport: async () => undefined,
  takeControl: () => undefined,
  releaseControl: () => undefined,
  viewerOpened: () => undefined,
  viewerClosed: () => undefined,
  control: () => ({ holder: "agent", isAgentActing: false, lastAgentActionAt: null }),
  controlHolder: () => undefined,
  onControl: () => () => undefined,
};

/** Bun's client WebSocket, which takes headers; the DOM typing in scope only knows protocols. */
const HeaderWebSocket = WebSocket as unknown as new (url: string, options: Bun.WebSocketOptions) => WebSocket;

/** The first message of a socket to `path`, or how it closed without one. */
async function firstMessage(address: string, path: string, token: string, headers: Record<string, string> = {}): Promise<unknown> {
  const socket = new HeaderWebSocket(`${address}${path}`, { headers: { authorization: `Bearer ${token}`, ...headers } });
  try {
    return await new Promise((resolve) => {
      socket.onmessage = (event) => resolve(JSON.parse(String(event.data)));
      socket.onclose = () => resolve("closed");
    });
  } finally {
    socket.close();
  }
}

test("one websocket handler serves engine event sockets and browser stream sockets, both behind the full token", async () => {
  const engine = createEngineBridge({ connect: async () => Promise.reject(new EngineError("unavailable", "no engine")) });
  const server = startServer({ hostname: "127.0.0.1", port: 0, tokens: TOKENS, health: { ok: true, piVersion: "0" }, engine, browserSessions: idleSessions });
  const address = `ws://127.0.0.1:${server.port}`;
  try {
    const browser = await firstMessage(address, `${BROWSER_STREAM_PATH}?session=thread-1`, TOKENS.full);
    const events = await firstMessage(address, `${EVENTS_PATH}?session=thread-1`, TOKENS.full);
    const refused = await firstMessage(address, `${BROWSER_STREAM_PATH}?session=thread-1`, TOKENS.gateway);

    expect(browser).toEqual({ type: "gigachad.status", holder: "agent", isHeldByYou: false, isAgentActing: false, lastAgentActionAt: null, isRunning: null });
    expect(events).toEqual({ type: "error", error: { code: "unavailable", message: "no engine" } });
    expect(refused).toBe("closed");
  } finally {
    server.stop(true);
  }
});

test("a further Claude login is posted to the backend, whose refusal is shown without the route", async () => {
  const posted: unknown[] = [];
  const backend = Bun.serve({
    port: 0,
    async fetch(request) {
      posted.push([request.method, new URL(request.url).pathname, await request.json()]);
      return Response.json({ detail: "This account is already stored" }, { status: 409 });
    },
  });
  const login = { type: "oauth" as const, access: "access", refresh: "refresh", expires: 1 };
  try {
    const stored = storeClaudeAccount(createBackendRequest(TOKENS.full, `http://127.0.0.1:${backend.port}`), login);

    await expect(stored).rejects.toEqual(new SignInRefused("This account is already stored"));
    expect(posted).toEqual([["POST", "/api/internal/tools/claude-accounts", { login }]]);
  } finally {
    backend.stop(true);
  }
});

describe("access", () => {
  const ROUTES_BEHIND_THE_FULL_TOKEN = [
    ["GET", "/health"],
    ["GET", "/usage"],
    ["GET", "/usage/credit"],
    ["POST", CALL_PATH],
    ["POST", "/logins/renew"],
    ["GET", "/logins"],
    ["POST", "/logins/sign-in"],
    ["GET", "/logins/sign-in/flow-1"],
    ["POST", "/logins/sign-in/flow-1/answer"],
    ["DELETE", "/logins/sign-in/flow-1"],
    ["POST", "/logins/sign-out"],
    ["GET", "/memory/tree"],
    ["PUT", "/tools/secret-values/request-1"],
    ["POST", "/tools/chat"],
    ["GET", "/v1"],
  ] as const;
  const SOCKET_PATHS = [`${EVENTS_PATH}?session=thread-1`, `${BROWSER_STREAM_PATH}?session=thread-1`];

  /** What ran behind the routes, by name. */
  let reached: string[];
  let server: ReturnType<typeof startServer>;
  let restoreCompletions: () => void;

  beforeEach(() => {
    reached = [];
    const models = spyOn(completionBridge, "models").mockImplementation(async () => {
      reached.push("models");
      return [];
    });
    const usage = spyOn(completionBridge, "usage").mockImplementation(async () => {
      reached.push("usage");
      throw new Error("no quota in tests");
    });
    restoreCompletions = () => {
      models.mockRestore();
      usage.mockRestore();
    };
    const engine = createEngineBridge({
      connect: async () => {
        reached.push("engine");
        throw new EngineError("unavailable", "no engine");
      },
    });
    const toolHost = {
      handle: async () => {
        reached.push("tools");
        return new Response(null, { status: 204 });
      },
    } as unknown as ToolHost;
    const watchedSessions: BrowserStreamSessions = {
      ...idleSessions,
      viewerOpened: () => void reached.push("browser"),
    };
    server = startServer({
      hostname: "127.0.0.1", port: 0, tokens: TOKENS, health: { ok: true, piVersion: "0" },
      engine, tools: toolHost, browserSessions: watchedSessions,
      logins: {
        handle: async () => {
          reached.push("logins");
          return new Response(null, { status: 204 });
        },
      },
    });
  });

  afterEach(() => {
    server.stop(true);
    restoreCompletions();
  });

  function call(method: string, path: string, headers: Record<string, string>): Promise<Response> {
    const body = method === "GET" ? undefined : JSON.stringify({ method: "transcript", args: ["thread-1"] });
    return fetch(`http://127.0.0.1:${server.port}${path}`, { method, headers, body });
  }

  test("the gateway token opens /v1", async () => {
    const response = await call("GET", "/v1/models", { authorization: `Bearer ${TOKENS.gateway}` });
    expect(response.status).toBe(200);
    expect(reached).toEqual(["models"]);
  });

  test.each(ROUTES_BEHIND_THE_FULL_TOKEN)("the gateway token does not open %s %s", async (method, path) => {
    const response = await call(method, path, { authorization: `Bearer ${TOKENS.gateway}` });
    expect(response.status).toBe(401);
    expect(reached).toEqual([]);
  });

  test.each(SOCKET_PATHS)("the gateway token does not open the socket %s", async (path) => {
    expect(await firstMessage(`ws://127.0.0.1:${server.port}`, path, TOKENS.gateway)).toBe("closed");
    expect(reached).toEqual([]);
  });

  test.each([
    ["full", "GET", "/v1/models", "http://localhost:2999"],
    ["gateway", "GET", "/v1/models", "http://localhost:2999"],
    ["full", "POST", CALL_PATH, "https://evil.example"],
    ["full", "PUT", "/tools/secret-values/request-1", "null"],
  ] as const)("the %s token with an Origin is refused: %s %s from %s", async (token, method, path, origin) => {
    const response = await call(method, path, { authorization: `Bearer ${TOKENS[token]}`, origin });
    expect(response.status).toBe(403);
    expect(reached).toEqual([]);
  });

  test.each(SOCKET_PATHS)("the full token with an Origin does not open the socket %s", async (path) => {
    const message = await firstMessage(`ws://127.0.0.1:${server.port}`, path, TOKENS.full, { origin: "https://evil.example" });
    expect(message).toBe("closed");
    expect(reached).toEqual([]);
  });
});

test("a slow engine call is logged once by its method, never with arguments; awaitTurn is not", async () => {
  let now = 0;
  const clock = spyOn(performance, "now").mockImplementation(() => now);
  const logged: string[] = [];
  const warn = spyOn(console, "warn").mockImplementation((message) => void logged.push(message));
  const answeringAfter = (milliseconds: number) => async () => void (now += milliseconds);
  const slowEngine = {
    send: answeringAfter(6_000),
    awaitTurn: answeringAfter(6_000),
    interrupt: answeringAfter(1_000),
    transcript: async () => {
      now += 7_000;
      throw new EngineError("unavailable", "no engine");
    },
  } as unknown as Engine;
  const engine = createEngineBridge({ connect: async () => slowEngine });
  const server = startServer({ hostname: "127.0.0.1", port: 0, tokens: TOKENS, health: { ok: true, piVersion: "0" }, engine });
  const call = (method: string, ...args: unknown[]) =>
    fetch(`http://127.0.0.1:${server.port}/engine/call`, {
      method: "POST",
      headers: { authorization: `Bearer ${TOKENS.full}` },
      body: JSON.stringify({ method, args }),
    });
  try {
    await call("send", "thread-1", { message: [{ type: "text", text: "private" }] });
    await call("awaitTurn", "turn-1");
    await call("interrupt", "thread-1");
    await expect(engine.connection.transcript("thread-1" as SessionId)).rejects.toThrow("no engine");

    expect(logged).toEqual([
      "genai-host: engine call send took 6.0 s (ok)",
      "genai-host: engine call transcript took 7.0 s (unavailable)",
    ]);
  } finally {
    server.stop(true);
    warn.mockRestore();
    clock.mockRestore();
  }
});

test("the event-loop watch logs a tick that came late by more than a second, and nothing for ticks on time", async () => {
  const logged: string[] = [];
  // A clock that runs with real time, plus a jump that plays a synchronous stall without blocking the test process.
  let stalled = 0;
  const stop = watchEventLoop((message) => logged.push(message), () => performance.now() + stalled);
  try {
    await Bun.sleep(700);
    expect(logged).toEqual([]);

    stalled = 1_800;
    await Bun.sleep(600);
    expect(logged).toHaveLength(1);
    expect(logged[0]).toMatch(/^genai-host: event loop blocked for 1\.\d s$/);
  } finally {
    stop();
  }
});

describe("POST /logins/renew", () => {
  const realFetch = globalThis.fetch;
  const savedAgentDir = process.env.PI_CODING_AGENT_DIR;
  let agentDir: string;

  beforeEach(async () => {
    agentDir = await mkdtemp(join(tmpdir(), "genai-host-logins-"));
    process.env.PI_CODING_AGENT_DIR = agentDir;
    const login = { type: "oauth", access: "sk-ant-oat-old", refresh: "refresh-old", expires: Date.now() + 40 * 60_000 };
    await writeFile(join(agentDir, "auth.json"), JSON.stringify({ anthropic: login }));
  });

  afterEach(async () => {
    globalThis.fetch = realFetch;
    if (savedAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
    else process.env.PI_CODING_AGENT_DIR = savedAgentDir;
    await rm(agentDir, { recursive: true, force: true });
  });

  /** The route's answer while the provider's token endpoint answers `renewal`. */
  async function renew(renewal: Response): Promise<{ status: number; body: string }> {
    const server = startServer({ hostname: "127.0.0.1", port: 0, tokens: TOKENS, health: { ok: true, piVersion: "0" } });
    globalThis.fetch = (async () => renewal) as unknown as typeof fetch;
    try {
      const answer = await realFetch(`http://127.0.0.1:${server.port}/logins/renew`, {
        method: "POST",
        headers: { authorization: `Bearer ${TOKENS.full}` },
        body: JSON.stringify({ provider: "anthropic", minValidityMs: 60 * 60_000 }),
      });
      return { status: answer.status, body: await answer.text() };
    } finally {
      server.stop(true);
    }
  }

  test("renews the login and answers without it", async () => {
    const answer = await renew(Response.json({ access_token: "sk-ant-oat-new", refresh_token: "refresh-new", expires_in: 28_800 }));

    expect(answer).toEqual({ status: 200, body: '{"ok":true}' });
    expect(await Bun.file(join(agentDir, "auth.json")).json()).toMatchObject({ anthropic: { refresh: "refresh-new" } });
  });

  test("a refused renewal answers 502 without the provider's words", async () => {
    const answer = await renew(new Response("refresh-old is revoked", { status: 400 }));

    expect(answer).toEqual({ status: 502, body: '{"error":"The login for anthropic could not be renewed"}' });
  });
});
