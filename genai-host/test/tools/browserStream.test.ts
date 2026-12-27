/**
 * The browser stream route (contract session-browser, "genai-host stream route") over a fake `BrowserSessions` and a fake
 * agent-browser stream server: no Chrome, no agent-browser.
 */
import { afterEach, expect, test } from "bun:test";
import type { Server, ServerWebSocket } from "bun";
import type { SessionId } from "harness-bridge";
import {
  BROWSER_STREAM_PATH,
  createBrowserStream,
  type BrowserControl,
  type BrowserStreamSessions,
  type BrowserStreamSocketData,
} from "../../src/tools/browserStream.ts";

const SESSION = "thread-1" as SessionId;
const FRAME = { type: "frame", seq: 1, data: "AAAA", metadata: { deviceWidth: 1440, deviceHeight: 900, timestamp: 1 } };
const MOUSE = { type: "input_mouse", eventType: "mouseMoved", x: 1, y: 2, button: "none" };

const servers: Server<unknown>[] = [];

afterEach(() => {
  for (const server of servers.splice(0)) server.stop(true);
});

/** Sessions whose control lives in memory, as the contract describes it. */
function fakeSessions(port: number): BrowserStreamSessions & { holder?: string; viewports: [number, number][]; viewerCount: number } {
  const listeners = new Set<(session: SessionId, control: BrowserControl) => void>();
  const sessions = {
    holder: undefined as string | undefined,
    viewports: [] as [number, number][],
    viewerCount: 0,
    streamPort: async () => port,
    runningStreamPort: async (): Promise<number | undefined> => port,
    viewerOpened: () => void (sessions.viewerCount += 1),
    viewerClosed: () => void (sessions.viewerCount -= 1),
    async setViewport(_session: SessionId, width: number, height: number) {
      sessions.viewports.push([width, height]);
    },
    readPage: async (): Promise<{ url: string; session: Record<string, string> }> => ({ url: "http://app.test/a", session: { tabs: "[1]" } }),
    control: (): BrowserControl => ({ holder: sessions.holder ? "human" : "agent", isAgentActing: false, lastAgentActionAt: null }),
    controlHolder: () => sessions.holder,
    takeControl(session: SessionId, holderId: string) {
      sessions.holder = holderId;
      for (const listener of listeners) listener(session, sessions.control());
    },
    releaseControl(session: SessionId, holderId: string) {
      if (sessions.holder !== holderId) return;
      sessions.holder = undefined;
      for (const listener of listeners) listener(session, sessions.control());
    },
    onControl(listener: (session: SessionId, control: BrowserControl) => void) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  };
  return sessions;
}

type Upstream = { port: number; received: unknown[]; socket: Promise<ServerWebSocket<undefined>>; query: Promise<string> };

/** A fake agent-browser stream server recording what reaches it. */
function fakeUpstream(): Upstream {
  const received: unknown[] = [];
  let connected!: (ws: ServerWebSocket<undefined>) => void;
  let queried!: (query: string) => void;
  const socket = new Promise<ServerWebSocket<undefined>>((resolve) => (connected = resolve));
  const query = new Promise<string>((resolve) => (queried = resolve));
  const server = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    fetch(request, server) {
      queried(new URL(request.url).search);
      return server.upgrade(request) ? undefined : new Response("no", { status: 400 });
    },
    websocket: {
      open: (ws) => connected(ws),
      message: (_ws, message) => void received.push(JSON.parse(String(message))),
    },
  });
  servers.push(server as Server<unknown>);
  return { port: server.port!, received, socket, query };
}

function serveRoute(sessions: BrowserStreamSessions, options?: { quietMs: number }): string {
  const route = createBrowserStream(sessions, options);
  const server = Bun.serve<BrowserStreamSocketData>({
    hostname: "127.0.0.1",
    port: 0,
    fetch: (request, server) => route.upgrade(request, new URL(request.url), server),
    websocket: route.websocket,
  });
  servers.push(server as Server<unknown>);
  return `ws://127.0.0.1:${server.port}${BROWSER_STREAM_PATH}?session=${SESSION}`;
}

type Client = { socket: WebSocket; messages: Record<string, unknown>[]; next(): Promise<Record<string, unknown>>; closed: Promise<CloseEvent> };

async function connect(address: string): Promise<Client> {
  const socket = new WebSocket(address);
  const messages: Record<string, unknown>[] = [];
  const waiting: ((message: Record<string, unknown>) => void)[] = [];
  socket.onmessage = (event) => {
    const message = JSON.parse(String(event.data));
    const waiter = waiting.shift();
    if (waiter) waiter(message);
    else messages.push(message);
  };
  const closed = new Promise<CloseEvent>((resolve) => socket.addEventListener("close", resolve));
  await new Promise((resolve) => socket.addEventListener("open", resolve));
  const next = () => {
    const queued = messages.shift();
    return queued ? Promise.resolve(queued) : new Promise<Record<string, unknown>>((resolve) => waiting.push(resolve));
  };
  return { socket, messages, next, closed };
}

/** Wait until `condition` holds, polling on the event loop. */
async function until(condition: () => boolean): Promise<void> {
  while (!condition()) await Bun.sleep(5);
}

const agentStatus = { type: "gigachad.status", holder: "agent", isHeldByYou: false, isAgentActing: false, lastAgentActionAt: null, isRunning: true };
const lookingStatus = { ...agentStatus, isRunning: null };

test("status on open, frames relayed unchanged, acks forwarded, input dropped unless this socket holds control", async () => {
  const upstream = fakeUpstream();
  const sessions = fakeSessions(upstream.port);
  const client = await connect(serveRoute(sessions));

  expect(await client.next()).toEqual(lookingStatus);
  expect(await client.next()).toEqual(agentStatus);
  expect(await upstream.query).toBe("?pacing=ack");
  (await upstream.socket).send(JSON.stringify(FRAME));
  expect(await client.next()).toEqual(FRAME);

  client.socket.send(JSON.stringify(MOUSE));
  client.socket.send(JSON.stringify({ type: "ack", seq: 1 }));
  await until(() => upstream.received.length === 1);

  client.socket.send(JSON.stringify({ type: "gigachad.control", take: true }));
  expect(await client.next()).toEqual({ ...agentStatus, holder: "human", isHeldByYou: true });
  client.socket.send(JSON.stringify(MOUSE));
  await until(() => upstream.received.length === 2);

  expect(upstream.received).toEqual([{ type: "ack", seq: 1 }, MOUSE]);
  client.socket.close();
});

test("a client reads the shown page's address and state, null when it cannot be read", async () => {
  const sessions = fakeSessions(fakeUpstream().port);
  const client = await connect(serveRoute(sessions));
  expect([await client.next(), await client.next()]).toEqual([lookingStatus, agentStatus]);

  client.socket.send(JSON.stringify({ type: "gigachad.read_page" }));
  expect(await client.next()).toEqual({ type: "gigachad.page", page: { url: "http://app.test/a", session: { tabs: "[1]" } } });

  sessions.readPage = async () => Promise.reject(new Error("no browser runs"));
  client.socket.send(JSON.stringify({ type: "gigachad.read_page" }));
  expect(await client.next()).toEqual({ type: "gigachad.page", page: null });
  client.socket.close();
});

test("a quiet stream holds the ack back until the agent acts again, and never pauses while a human holds control", async () => {
  const upstream = fakeUpstream();
  const sessions = fakeSessions(upstream.port);
  const client = await connect(serveRoute(sessions, { quietMs: 20 }));
  await upstream.socket;
  await Bun.sleep(40);

  client.socket.send(JSON.stringify({ type: "ack", seq: 1 }));
  await Bun.sleep(40);
  expect(upstream.received).toEqual([]);

  client.socket.send(JSON.stringify({ type: "gigachad.control", take: true }));
  await until(() => upstream.received.length === 1);
  await Bun.sleep(40);
  client.socket.send(JSON.stringify({ type: "ack", seq: 2 }));
  await until(() => upstream.received.length === 2);
  expect(upstream.received).toEqual([{ type: "ack", seq: 1 }, { type: "ack", seq: 2 }]);
  client.socket.close();
});

test("the ack of a viewer who returns after the quiet time goes upstream, so the panel gets the current frame", async () => {
  const upstream = fakeUpstream();
  const client = await connect(serveRoute(fakeSessions(upstream.port), { quietMs: 20 }));
  await upstream.socket;
  await Bun.sleep(40);

  client.socket.send(JSON.stringify({ type: "gigachad.resume" }));
  client.socket.send(JSON.stringify({ type: "ack", seq: 1 }));
  await until(() => upstream.received.length === 1);

  expect(upstream.received).toEqual([{ type: "ack", seq: 1 }]);
});

test("a viewport message resizes the page, sizes outside the limits are ignored", async () => {
  const upstream = fakeUpstream();
  const sessions = fakeSessions(upstream.port);
  const client = await connect(serveRoute(sessions));
  expect(await client.next()).toEqual(lookingStatus);
  expect(await client.next()).toEqual(agentStatus);

  client.socket.send(JSON.stringify({ type: "gigachad.viewport", width: 960.4, height: 1700 }));
  client.socket.send(JSON.stringify({ type: "gigachad.viewport", width: 10, height: 1700 }));
  client.socket.send(JSON.stringify({ type: "gigachad.viewport", width: "960", height: 1700 }));
  await until(() => sessions.viewports.length === 1);
  await Bun.sleep(20);
  expect(sessions.viewports).toEqual([[960, 1700]]);
  client.socket.close();
});

test("another socket taking control is told to this one, and closing the holder releases its control", async () => {
  const upstream = fakeUpstream();
  const sessions = fakeSessions(upstream.port);
  const address = serveRoute(sessions);
  const watcher = await connect(address);
  const taker = await connect(address);
  expect(await watcher.next()).toEqual(lookingStatus);
  expect(await watcher.next()).toEqual(agentStatus);
  expect(await taker.next()).toEqual(lookingStatus);
  expect(await taker.next()).toEqual(agentStatus);

  taker.socket.send(JSON.stringify({ type: "gigachad.control", take: true }));
  expect(await watcher.next()).toEqual({ ...agentStatus, holder: "human" });

  taker.socket.close();
  expect(await watcher.next()).toEqual(agentStatus);
  expect(sessions.holder).toBeUndefined();
  watcher.socket.close();
});

test("the upstream closing closes the client with 1012", async () => {
  const upstream = fakeUpstream();
  const client = await connect(serveRoute(fakeSessions(upstream.port)));

  (await upstream.socket).close();

  expect((await client.closed).code).toBe(1012);
});

test("a browser that fails to start closes the client with 1011 and the reason", async () => {
  const sessions = { ...fakeSessions(0), runningStreamPort: async () => Promise.reject(new Error("agent-browser 0.40.0 is too old")) };
  const client = await connect(serveRoute(sessions));

  const closed = await client.closed;

  expect({ code: closed.code, reason: closed.reason }).toEqual({ code: 1011, reason: "browser did not start: agent-browser 0.40.0 is too old" });
});

test("an open socket counts as a viewer of its session until it closes", async () => {
  const sessions = fakeSessions(fakeUpstream().port);
  const client = await connect(serveRoute(sessions));
  expect(sessions.viewerCount).toBe(1);

  client.socket.close();
  await client.closed;
  await until(() => sessions.viewerCount === 0);
});

test("watching starts no browser: the socket waits for the client's start", async () => {
  const upstream = fakeUpstream();
  const starts: number[] = [];
  const sessions = {
    ...fakeSessions(upstream.port),
    runningStreamPort: async () => undefined,
    streamPort: async () => starts.push(1) && upstream.port,
  };
  const client = await connect(serveRoute(sessions));
  expect(await client.next()).toEqual(lookingStatus);
  expect(await client.next()).toEqual({ ...agentStatus, isRunning: false });
  expect(starts).toEqual([]);

  client.socket.send(JSON.stringify({ type: "gigachad.start" }));
  await upstream.socket;
  expect(await client.next()).toEqual(agentStatus);
  expect(starts).toEqual([1]);
  client.socket.close();
});

test("a waiting socket connects once the agent starts the browser", async () => {
  const upstream = fakeUpstream();
  const sessions = fakeSessions(upstream.port);
  let port: number | undefined;
  sessions.runningStreamPort = async () => port;
  const client = await connect(serveRoute(sessions));
  await client.next();
  await client.next();

  port = upstream.port;
  sessions.takeControl(SESSION, "someone");
  await upstream.socket;
  client.socket.close();
});
