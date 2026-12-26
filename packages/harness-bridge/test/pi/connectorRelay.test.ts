// The connector relay on loopback, with a fake of the harness's logins and a small server that records what reaches it:
// who may use a session's token, what passes in both directions, and what the agent reads when a login is refused.
import { afterEach, beforeEach, expect, test } from "bun:test";

import type { McpServer } from "harness-bridge";

import type { ConnectorCredentials } from "../../src/pi/connectorLogins";
import { ConnectorRelay } from "../../src/pi/service/connectorRelay";

const LOGIN = "Bearer the-login";
const REFUSAL = "invalid_token: raw text of the server";
const CALL = JSON.stringify({ jsonrpc: "2.0", id: 7, method: "tools/call", params: {} });

type HttpServer = Extract<McpServer, { url: string }>;

let relay: ConnectorRelay;
/** The headers of each request that reached the server. */
let received: Headers[];
let answer: (request: Request) => Response;
let upstream: ReturnType<typeof Bun.serve>;

const credentials: ConnectorCredentials = {
  fetch: (server, { method, headers, body, signal }) => {
    const headersWithLogin = new Headers(headers);
    headersWithLogin.set("Authorization", LOGIN);
    return fetch((server as HttpServer).url, { method, headers: headersWithLogin, body, signal });
  },
  environment: async () => ({ API_KEY: "the-key" }),
};

beforeEach(() => {
  received = [];
  answer = () => Response.json({});
  upstream = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    fetch: (request) => {
      received.push(new Headers(request.headers));
      return answer(request);
    },
  });
  relay = new ConnectorRelay(credentials);
});

afterEach(async () => {
  await relay.close();
  await upstream.stop(true);
});

function connector(name: string): McpServer {
  return { name, url: `http://127.0.0.1:${upstream.port}/mcp`, isOnDemand: true, signIn: { type: "browser" } };
}

/** Sends `body` to `server` as Pi does from the session's `mcp.json`. */
function post(server: McpServer, body = CALL, headers: Record<string, string> = {}): Promise<Response> {
  const { url, headers: ownHeaders } = server as HttpServer;
  return fetch(url, { method: "POST", body, headers: { ...ownHeaders, ...headers } });
}

test("a request reaches the server with the login, and an MCP session lasts over requests", async () => {
  answer = () => Response.json({}, { headers: { "Mcp-Session-Id": "s-1", "Set-Cookie": "a=b" } });
  const linear = await relay.openSession().connect(connector("linear"));

  const first = await post(linear);
  await post(linear, CALL, { "Mcp-Session-Id": first.headers.get("mcp-session-id")! });

  expect(received.map((headers) => headers.get("authorization"))).toEqual([LOGIN, LOGIN]);
  expect(received.map((headers) => headers.get("mcp-session-id"))).toEqual([null, "s-1"]);
  expect(first.headers.get("set-cookie")).toBeNull();
});

test("a streamed answer arrives piece by piece", async () => {
  const stream = new TransformStream<Uint8Array, Uint8Array>();
  const writer = stream.writable.getWriter();
  const encoder = new TextEncoder();
  answer = () => new Response(stream.readable, { headers: { "Content-Type": "text/event-stream" } });
  const linear = await relay.openSession().connect(connector("linear"));

  void writer.write(encoder.encode("data: 1\n\n"));
  const reader = (await post(linear)).body!.getReader();
  const readPiece = async () => new TextDecoder().decode((await reader.read()).value);
  // The relay's comment comes first, alone or in one chunk with the server's first piece.
  let opening = await readPiece();
  while (!opening.endsWith("data: 1\n\n")) opening += await readPiece();
  // The next piece is only sent once the first one arrived.
  void writer.write(encoder.encode("data: 2\n\n"));
  const second = await readPiece();
  await writer.close();

  expect([opening, second]).toEqual([":\n\ndata: 1\n\n", "data: 2\n\n"]);
  expect((await reader.read()).done).toBe(true);
});

test("an event stream is answered before the server sends its first event", async () => {
  const silent = () => new Response(new ReadableStream(), { headers: { "Content-Type": "text/event-stream" } });
  const quiet = new ConnectorRelay({ ...credentials, fetch: async () => silent() });
  try {
    const answered = await post(await quiet.openSession().connect(connector("linear")));

    expect(answered.status).toBe(200);
    await answered.body!.cancel();
  } finally {
    await quiet.close();
  }
});

test("without a token or with another session's, nothing is forwarded", async () => {
  const linear = (await relay.openSession().connect(connector("linear"))) as HttpServer;
  const notion = (await relay.openSession().connect(connector("notion"))) as HttpServer;

  const answers = [await post({ ...linear, headers: {} }), await post({ ...linear, headers: notion.headers })];

  expect(answers.map(({ status }) => status)).toEqual([401, 401]);
  expect(received).toEqual([]);
});

test("a session's end closes its open streams, and its token opens nothing after", async () => {
  answer = () => new Response(new ReadableStream({ start: (controller) => controller.enqueue("data: 1\n\n") }));
  const session = relay.openSession();
  const linear = await session.connect(connector("linear"));
  const reader = (await post(linear)).body!.getReader();
  await reader.read();

  session.close();

  const streamEnd = await reader.read().then(({ done }) => done, () => true);
  expect(streamEnd).toBe(true);
  expect((await post(linear)).status).toBe(401);
  expect(received).toHaveLength(1);
});

test("a refused login answers one sentence naming the connector, never the server's text or challenge", async () => {
  const linear = await relay.openSession().connect(connector("linear"));
  const notification = JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized" });

  for (const status of [401, 403]) {
    answer = () => new Response(REFUSAL, { status, headers: { "WWW-Authenticate": `Bearer error="invalid_token"` } });

    const call = (await (await post(linear)).json()) as { id: number; error: { message: string } };
    expect(call.id).toBe(7);
    expect(call.error.message).toContain("linear");
    expect(call.error.message).not.toContain(REFUSAL);

    const refusedNotification = await post(linear, notification);
    expect(refusedNotification.ok).toBe(false);
    expect(refusedNotification.status).not.toBe(401);
    expect(refusedNotification.headers.get("www-authenticate")).toBeNull();
    expect(await refusedNotification.text()).toBe(call.error.message);
  }
});

test("a request that cannot be sent is answered with an error naming the connector", async () => {
  const failing = new ConnectorRelay({ ...credentials, fetch: () => Promise.reject(new Error("the login file is damaged")) });
  try {
    const call = await post(await failing.openSession().connect(connector("linear")));

    expect(await call.json()).toMatchObject({ id: 7, error: { message: expect.stringContaining("linear") } });
  } finally {
    await failing.close();
  }
});

test("a stdio server's key joins its own environment", async () => {
  const signIn = { type: "key", environmentVariable: "API_KEY" } as const;
  const server: McpServer = { name: "local", command: "/bin/server", args: [], env: { MODE: "read" }, signIn };

  expect(await relay.openSession().connect(server)).toMatchObject({ env: { MODE: "read", API_KEY: "the-key" } });
});

test("a stdio server's key whose login cannot be read counts as not replaced", async () => {
  let isReadable = true;
  const unreadable = new ConnectorRelay({
    ...credentials,
    environment: async () => {
      if (!isReadable) throw new Error("damaged login file");
      return { API_KEY: "the-key" };
    },
  });
  const session = unreadable.openSession();
  await session.connect({ name: "local", command: "/bin/server", args: [] });
  isReadable = false;

  expect(await session.hasReplacedKeys()).toBe(false);
});
