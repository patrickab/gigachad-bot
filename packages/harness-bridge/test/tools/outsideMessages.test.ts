// How the tool server serves contract `outside-session-messages`, with a fake of the contract's `SessionDelivery`
// registered in place of the message pools.
import { afterEach, describe, expect, test } from "bun:test";
import type { SessionId } from "../../src/contract";
import {
  registerSessionDelivery,
  type SessionDelivery,
  type SessionTransport,
} from "../../src/messagePools/sessionDelivery";
import type { MessagePools } from "../../src/messagePools/types";
import { createToolServer, type ToolServer, type ToolServerOptions } from "../../src/tools";
import { FakeEngine } from "../support/fakeEngine";

const FIXED_TOKEN = "f".repeat(64);
const SESSION = "terminal/1" as SessionId;
const MESSAGE = { id: "message 1", text: "From reviewer:\nplease look", summary: "reviewer asks" };

class FakeSessionDelivery implements SessionDelivery {
  transport: SessionTransport | undefined;
  readonly openedStreams: SessionId[] = [];
  readonly confirmations: { session: SessionId; id: string }[] = [];
  isStopped = false;
  confirm: SessionDelivery["confirm"] = (session, id) => {
    this.confirmations.push({ session, id });
    return id === MESSAGE.id ? "recorded" : "unknown";
  };

  start(transport: SessionTransport): void {
    this.transport = transport;
  }

  streamOpened(session: SessionId): void {
    this.openedStreams.push(session);
  }

  stop(): void {
    this.isStopped = true;
  }
}

let openServers: ToolServer[] = [];

async function startServer(overrides: Partial<ToolServerOptions> = {}) {
  const server = await createToolServer({
    name: "consumer",
    engine: new FakeEngine([]),
    tools: [],
    fixedTokens: [{ token: FIXED_TOKEN, role: "terminal", tools: [] }],
    ...overrides,
  });
  openServers.push(server);
  return server;
}

async function startServerWithPools() {
  const delivery = new FakeSessionDelivery();
  const messagePools = {} as MessagePools;
  registerSessionDelivery(messagePools, delivery);
  const server = await startServer({ messagePools });
  return { server, delivery };
}

/** `token: null` sends no `Authorization` header. */
function requestSession(server: ToolServer, path: string, init: RequestInit = {}, token: string | null = FIXED_TOKEN) {
  const authorization: Record<string, string> = token === null ? {} : { Authorization: `Bearer ${token}` };
  return fetch(`${server.url}/sessions/${encodeURIComponent(SESSION)}/${path}`, {
    ...init,
    headers: { ...authorization, ...init.headers },
  });
}

function confirmMessage(server: ToolServer, id: string, token: string | null = FIXED_TOKEN, method = "POST") {
  return requestSession(server, `messages/${encodeURIComponent(id)}/confirm`, { method }, token);
}

/** The event blocks of a new stream of `SESSION`, comments left out. */
async function openEvents(server: ToolServer, lastEventId?: string) {
  const headers: Record<string, string> = lastEventId === undefined ? {} : { "Last-Event-ID": lastEventId };
  const response = await requestSession(server, "events", { headers });
  const reader = response.body!.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  return async function next(): Promise<{ id?: string; event: string; data: unknown }> {
    while (true) {
      const end = buffer.indexOf("\n\n");
      if (end === -1) {
        const chunk = await reader.read();
        if (chunk.done) throw new Error("The event stream ended");
        buffer += chunk.value;
        continue;
      }
      const block = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      if (block.startsWith(":")) continue;
      const fields = Object.fromEntries(block.split("\n").map((line) => line.split(/: (.*)/s, 2)));
      return { ...fields, data: JSON.parse(fields.data) };
    }
  };
}

afterEach(async () => {
  await Promise.all(openServers.map((server) => server.close()));
  openServers = [];
});

test("a server whose message pools refuse to start stops listening", async () => {
  const probe = Bun.serve({ port: 0, hostname: "127.0.0.1", fetch: () => new Response() });
  const { port } = probe;
  await probe.stop(true);
  const delivery = new FakeSessionDelivery();
  delivery.start = () => {
    throw new Error("taken");
  };
  const messagePools = {} as MessagePools;
  registerSessionDelivery(messagePools, delivery);

  await expect(startServer({ messagePools, port })).rejects.toThrow("taken");

  await expect(fetch(`http://127.0.0.1:${port}/mcp`)).rejects.toThrow();
});

describe("message events", () => {
  test("an offered message reaches every open stream of its session, without a cursor", async () => {
    const { server, delivery } = await startServerWithPools();
    const streams = [await openEvents(server), await openEvents(server)];

    delivery.transport!.offer(SESSION, MESSAGE);

    for (const next of streams) expect(await next()).toStrictEqual({ event: "message", data: MESSAGE });
  });

  test("an offered message leaves the cursor of a following wake resumable and is not replayed", async () => {
    const { server, delivery } = await startServerWithPools();
    await server.wake(SESSION, "first");
    await server.wake(SESSION, "second");
    const next = await openEvents(server);
    delivery.transport!.offer(SESSION, MESSAGE);
    await next();
    await server.wake(SESSION, "third");
    const third = await next();

    await server.wake(SESSION, "fourth");
    const resumed = await openEvents(server, third.id);

    expect((await resumed()).data).toEqual({ line: "fourth" });
  });

  test("every opened stream is reported to the delivery, with and without Last-Event-ID", async () => {
    const { server, delivery } = await startServerWithPools();
    await server.wake(SESSION, "first");
    await server.wake(SESSION, "second");
    const next = await openEvents(server);
    await server.wake(SESSION, "third");

    await openEvents(server, (await next()).id);

    expect(delivery.openedStreams).toEqual([SESSION, SESSION]);
  });

  test("closing the server stops the delivery", async () => {
    const { server, delivery } = await startServerWithPools();

    await server.close();

    expect(delivery.isStopped).toBe(true);
  });
});

describe("confirm route", () => {
  test("records the message of the session and answers 204", async () => {
    const { server, delivery } = await startServerWithPools();

    const response = await confirmMessage(server, MESSAGE.id);

    expect(response.status).toBe(204);
    expect(delivery.confirmations).toEqual([{ session: SESSION, id: MESSAGE.id }]);
  });

  test("answers 404 for a message the delivery does not know", async () => {
    const { server } = await startServerWithPools();

    expect((await confirmMessage(server, "other")).status).toBe(404);
  });

  test("answers 401 to a missing, unknown or issued token and records nothing", async () => {
    const { server, delivery } = await startServerWithPools();
    const grant = server.issue({ role: "worker", tools: [] });
    await grant.bind(SESSION);
    if (!("url" in grant.mcpServer)) throw new Error("A grant's MCP entry is an HTTP entry");
    const issuedToken = grant.mcpServer.headers!.Authorization!.slice("Bearer ".length);

    for (const token of [null, "unknown", issuedToken]) {
      expect((await confirmMessage(server, MESSAGE.id, token)).status).toBe(401);
    }
    expect(delivery.confirmations).toEqual([]);
  });

  test("answers 405 to another method", async () => {
    const { server } = await startServerWithPools();

    expect((await confirmMessage(server, MESSAGE.id, FIXED_TOKEN, "GET")).status).toBe(405);
  });

  test("answers 500 when recording fails", async () => {
    const { server, delivery } = await startServerWithPools();
    delivery.confirm = () => {
      throw new Error("disk full");
    };

    expect((await confirmMessage(server, MESSAGE.id)).status).toBe(500);
  });

  test("answers 404 without message pools", async () => {
    const server = await startServer();

    expect((await confirmMessage(server, MESSAGE.id)).status).toBe(404);
  });
});
