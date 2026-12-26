/**
 * Terminal Pi's wake extension (`pi-extensions/tool-server-wake.ts`) against a real kit tool server with a fixed token
 * and message pools. Pi is a stub with what the extension relies on: entries, the queue of a running agent, settling.
 */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import type { Engine, SessionId } from "harness-bridge";
import { openMessagePools, type MessagePools, type PoolOwner } from "harness-bridge/message-pools";
import { createToolServer, type Tool, type ToolContext, type ToolServer } from "harness-bridge/tools";

// Imported by a path tsc does not follow: genai-host's type project cannot resolve the Pi packages from
// pi-extensions/ (its own tsconfig maps them); bun resolves them at runtime through that tsconfig.
const EXTENSION_PATH = "../../pi-extensions/tool-server-wake.ts";
const { default: toolServerWake, SESSION_ENV } = (await import(EXTENSION_PATH)) as {
  default: (pi: ExtensionAPI) => void;
  SESSION_ENV: string;
};

const TOKEN = "fixed-test-token";
const OWN_SESSION = "pi-own" as SessionId;
const OTHER_SESSION = "pi-other" as SessionId;
const ENV_NAMES = ["GIGACHAD_TOOLS_TOKEN", "GIGACHAD_TOOLS_PORT", SESSION_ENV];

type Handler = (event: unknown, ctx: ExtensionContext) => unknown;
type SentMessage = { customType: string; content: unknown; options: unknown };
type CustomMessage = { customType: string; content: string; display: boolean; details?: unknown };
type SendOptions = { triggerTurn: boolean; deliverAs: string };

const POOL = { name: "crew", purpose: "Builds the thing" };
const SEATED_SESSIONS = [OWN_SESSION, OTHER_SESSION];
const owner: PoolOwner = {
  seatsOf: async (session) => (SEATED_SESSIONS.includes(session) ? [{ pool: POOL, address: session }] : []),
  members: async () => SEATED_SESSIONS.map((address) => ({ address, name: null, role: "builds", isAboveViewer: false })),
  standing: async () => ({ state: "member" }),
};

const engine = {
  send: async () => {
    throw new Error("a fixed-token session is never woken through the engine");
  },
} as unknown as Engine;

let directory: string;
let pools: MessagePools;
let intercom: Tool;
let server: ToolServer;
let savedEnv: Record<string, string | undefined>;
const realFetch = globalThis.fetch;

beforeEach(async () => {
  savedEnv = Object.fromEntries(ENV_NAMES.map((name) => [name, process.env[name]]));
  directory = await mkdtemp(join(tmpdir(), "terminal-wake-"));
  pools = await openMessagePools({ owner, engine, statePath: join(directory, "messages.sqlite") });
  intercom = pools.tool({ name: "intercom" });
  server = await createToolServer({
    name: "gigachad",
    engine,
    tools: [intercom],
    fixedTokens: [{ token: TOKEN, role: "supervisor", tools: ["intercom"] }],
    messagePools: pools,
  });
  process.env.GIGACHAD_TOOLS_TOKEN = TOKEN;
  process.env.GIGACHAD_TOOLS_PORT = new URL(server.url).port;
});

afterEach(async () => {
  globalThis.fetch = realFetch;
  for (const name of ENV_NAMES) {
    if (savedEnv[name] === undefined) delete process.env[name];
    else process.env[name] = savedEnv[name];
  }
  await server.close();
  await pools.close();
  await rm(directory, { recursive: true });
});

/** The extension loaded into a stubbed Pi, recording what it sends. */
function loadExtension() {
  const handlers = new Map<string, Handler>();
  const sent: SentMessage[] = [];
  let onSent = () => {};
  const pi = {
    on: (event: string, handler: Handler) => handlers.set(event, handler),
    registerMessageRenderer: () => {},
    sendMessage: (message: { customType: string; content: unknown }, options: unknown) => {
      sent.push({ customType: message.customType, content: message.content, options });
      onSent();
    },
  } as unknown as ExtensionAPI;
  toolServerWake(pi);
  const ctx = {
    sessionManager: { getSessionId: () => OWN_SESSION },
    ui: { notify: () => {} },
  } as unknown as ExtensionContext;
  return {
    sent,
    emit: (event: string) => handlers.get(event)?.({ type: event }, ctx),
    nextSent: () => new Promise<void>((resolve) => (onSent = resolve)),
  };
}

/** A terminal Pi with the extension loaded and its session started; `entries` are what a resumed session holds. */
function startPi(options: { entries?: CustomMessage[]; isRunning?: boolean; sessionFile?: string } = {}) {
  const handlers = new Map<string, Handler>();
  const entries = [...(options.entries ?? [])];
  const given: Array<{ message: CustomMessage; options: SendOptions }> = [];
  let queue: CustomMessage[] = [];
  let isRunning = options.isRunning ?? false;

  const ctx = {
    isIdle: () => !isRunning,
    sessionManager: {
      getSessionId: () => OWN_SESSION,
      getSessionFile: () => options.sessionFile,
      getEntries: () => entries.map((entry) => ({ type: "custom_message", ...entry })),
    },
    ui: { notify: () => {} },
  } as unknown as ExtensionContext;

  /** The agent takes `message`: handlers see it before the session holds it and may replace it. */
  function take(message: CustomMessage): void {
    const result = handlers.get("message_end")?.({ message: { role: "custom", ...message } }, ctx);
    entries.push((result as { message: CustomMessage } | undefined)?.message ?? message);
  }

  toolServerWake({
    on: (event: string, handler: Handler) => handlers.set(event, handler),
    registerMessageRenderer: () => {},
    sendMessage: (message: CustomMessage, sendOptions: SendOptions) => {
      given.push({ message, options: sendOptions });
      if (isRunning) queue.push(message);
      else if (sendOptions.triggerTurn) {
        isRunning = true;
        take(message);
      } else entries.push(message);
    },
  } as unknown as ExtensionAPI);

  function settle(aborted: boolean): void {
    isRunning = false;
    handlers.get("agent_settled")?.({ aborted }, ctx);
  }

  handlers.get("session_start")?.({}, ctx);
  runningPis.push(() => handlers.get("session_shutdown")?.({}, ctx));
  return {
    entries,
    given,
    isRunning: () => isRunning,
    takeQueued: () => queue.splice(0).forEach(take),
    /** Esc in the terminal: Pi clears its queue, then the run settles as aborted. */
    pressEscape: () => {
      queue = [];
      settle(true);
    },
    /** `/compact` interrupts the run and keeps the queue. */
    interruptKeepingQueue: () => settle(true),
    /** Alt+Up in the terminal: Pi clears its queue, the run goes on and ends by itself. */
    dequeueAndFinish: () => {
      queue = [];
      settle(false);
    },
  };
}

const runningPis: Array<() => void> = [];
afterEach(() => runningPis.splice(0).forEach((shutdown) => shutdown()));

/** Another session of the pool sends `text` to the own one. */
async function sendToOwn(text: string): Promise<void> {
  const context = { session: OTHER_SESSION, signal: new AbortController().signal } as ToolContext;
  const result = await intercom.call({ action: "send", to: OWN_SESSION, message: text }, context);
  if (result.isError) throw new Error(result.text);
}

/** What the server offers a newly opened stream of the own session, which every other open stream gets as well. */
async function offeredAgain(): Promise<{ id: string; text: string }> {
  const reader = new AbortController();
  const response = await realFetch(`${server.url}/sessions/${OWN_SESSION}/events`, {
    headers: { Authorization: `Bearer ${TOKEN}` },
    signal: reader.signal,
  });
  let received = "";
  try {
    for await (const chunk of response.body!) {
      received += new TextDecoder().decode(chunk);
      const data = /event: message\ndata: (.*)\n\n/.exec(received)?.[1];
      if (data !== undefined) return JSON.parse(data);
    }
  } finally {
    reader.abort();
  }
  throw new Error("The stream ended without a message");
}

/** Records the status of each confirmation; the first `failures` of them never reach the server. */
function watchConfirmations(options: { failures: number } = { failures: 0 }): number[] {
  const statuses: number[] = [];
  let remainingFailures = options.failures;
  globalThis.fetch = (async (input: string, init?: RequestInit) => {
    if (!input.endsWith("/confirm")) return realFetch(input, init);
    const response = remainingFailures-- > 0 ? new Response(null, { status: 500 }) : await realFetch(input, init);
    statuses.push(response.status);
    return response;
  }) as typeof fetch;
  return statuses;
}

async function until(condition: () => boolean): Promise<void> {
  while (!condition()) await Bun.sleep(10);
}

const textsOf = (messages: CustomMessage[]) => messages.map((message) => message.content);

/** Resolves once the extension's event stream answered, i.e. the server holds it as a reader. */
function streamConnected(): Promise<void> {
  return new Promise((resolve) => {
    globalThis.fetch = (async (...args: Parameters<typeof fetch>) => {
      const response = await realFetch(...args);
      resolve();
      return response;
    }) as typeof fetch;
  });
}

test("session start names the session for the MCP entry's session header", () => {
  delete process.env.GIGACHAD_TOOLS_TOKEN;
  const extension = loadExtension();
  extension.emit("session_start");
  expect(process.env[SESSION_ENV]).toBe(OWN_SESSION);
});

test("the own session's wake line triggers one turn; its other events and another session's lines trigger none", async () => {
  const extension = loadExtension();
  const connected = streamConnected();
  extension.emit("session_start");
  await connected;

  const woken = extension.nextSent();
  await server.wake(OTHER_SESSION, "not for you");
  server.status(OWN_SESSION, "runs", "1 running");
  await server.wake(OWN_SESSION, "process build exited 0");
  await woken;

  extension.emit("session_shutdown");

  expect(extension.sent).toEqual([
    {
      customType: "gigachad-tools-wake",
      content: "process build exited 0",
      options: { triggerTurn: true, deliverAs: "followUp" },
    },
  ]);
});

test("an idle session starts a turn with a message and confirms it", async () => {
  const confirmations = watchConfirmations();
  const pi = startPi();
  await sendToOwn("hello");
  await until(() => confirmations.length === 1);

  expect(confirmations).toEqual([204]);
  expect(pi.isRunning()).toBe(true);
  expect(textsOf(pi.entries)).toEqual([expect.stringContaining("hello")]);
});

test("a running session gets a message once, confirms it only when it holds it, and then gets the next", async () => {
  const confirmations = watchConfirmations();
  const pi = startPi({ isRunning: true });
  await sendToOwn("first");
  await sendToOwn("second");
  await until(() => pi.given.length === 1);
  expect(pi.given[0]!.options).toEqual({ triggerTurn: true, deliverAs: "steer" });

  // Two looks at the entries pass; the server still has the first message to offer.
  await Bun.sleep(2_200);
  expect((await offeredAgain()).text).toContain("first");
  expect(confirmations).toEqual([]);
  expect(pi.given).toHaveLength(1);

  pi.takeQueued();
  await until(() => pi.given.length === 2);
  expect(confirmations).toEqual([204]);
  expect(pi.given[1]!.message.content).toContain("second");
});

test("a resumed session that holds the message only confirms it", async () => {
  watchConfirmations({ failures: Number.POSITIVE_INFINITY });
  const crashed = startPi();
  await sendToOwn("hello");
  await until(() => crashed.entries.length === 1);
  runningPis.splice(0).forEach((shutdown) => shutdown());

  const confirmations = watchConfirmations();
  const resumed = startPi({ entries: crashed.entries });
  await until(() => confirmations.length === 1);
  expect(confirmations).toEqual([204]);
  expect(resumed.given).toEqual([]);
});

test("a failed confirmation is repeated without a new event", async () => {
  const confirmations = watchConfirmations({ failures: 1 });
  const pi = startPi();
  await sendToOwn("hello");
  await until(() => confirmations.length === 2);

  expect(confirmations).toEqual([500, 204]);
  expect(pi.given).toHaveLength(1);
});

test("a message is not confirmed before Pi wrote the session's file", async () => {
  const confirmations = watchConfirmations();
  const sessionFile = join(directory, "session.jsonl");
  const pi = startPi({ sessionFile });
  await sendToOwn("hello");
  await until(() => pi.entries.length === 1);
  await Bun.sleep(1_200);
  expect(confirmations).toEqual([]);

  await writeFile(sessionFile, "");
  await until(() => confirmations.length === 1);
  expect(confirmations).toEqual([204]);
});

test("a message the user's interrupt dropped ends up in the session without a turn, and the next one follows", async () => {
  watchConfirmations();
  const pi = startPi({ isRunning: true });
  await sendToOwn("first");
  await until(() => pi.given.length === 1);

  pi.pressEscape();
  expect(textsOf(pi.entries)).toEqual([expect.stringContaining("first")]);
  expect(pi.isRunning()).toBe(false);

  await sendToOwn("second");
  await until(() => pi.entries.length === 2);
  expect(pi.entries[1]!.content).toContain("second");
});

test("a message dropped from the queue of a run that ends by itself starts a turn", async () => {
  const pi = startPi({ isRunning: true });
  await sendToOwn("hello");
  await until(() => pi.given.length === 1);

  pi.dequeueAndFinish();
  expect(textsOf(pi.entries)).toEqual([expect.stringContaining("hello")]);
  expect(pi.isRunning()).toBe(true);
});

test("a copy that an interrupt left in the queue does not give the agent the text twice", async () => {
  const pi = startPi({ isRunning: true });
  await sendToOwn("hello");
  await until(() => pi.given.length === 1);

  pi.interruptKeepingQueue();
  pi.takeQueued();
  expect(textsOf(pi.entries).filter((text) => text.includes("hello"))).toHaveLength(1);
});
