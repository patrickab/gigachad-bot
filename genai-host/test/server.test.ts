/**
 * `server.ts`: the event-loop watch, and the one websocket handler serving engine event and browser stream sockets
 * behind the full token, over a failing engine and browser sessions that never start a browser.
 */
import { expect, test } from "bun:test";
import { EngineError } from "harness-bridge";
import { createEngineBridge, EVENTS_PATH } from "../src/engine/index.ts";
import { startServer, watchEventLoop } from "../src/server.ts";
import { BROWSER_STREAM_PATH, type BrowserStreamSessions } from "../src/tools/browserStream.ts";

const TOKENS = { full: "full-token", gateway: "gateway-token" };

/** Sessions whose browser never starts: the route answers its status before the upstream exists. */
const idleSessions: BrowserStreamSessions = {
  streamPort: () => new Promise(() => undefined),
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
async function firstMessage(address: string, path: string, token: string): Promise<unknown> {
  const socket = new HeaderWebSocket(`${address}${path}`, { headers: { authorization: `Bearer ${token}` } });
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

    expect(browser).toEqual({ type: "gigachad.status", holder: "agent", isHeldByYou: false, isAgentActing: false, lastAgentActionAt: null });
    expect(events).toEqual({ type: "error", error: { code: "unavailable", message: "no engine" } });
    expect(refused).toBe("closed");
  } finally {
    server.stop(true);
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
