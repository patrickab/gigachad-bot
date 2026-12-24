/** Terminal Pi's wake extension (`pi-extensions/tool-server-wake.ts`) against a real kit tool server with a fixed token. */
import { afterEach, beforeEach, expect, test } from "bun:test";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import type { Engine, SessionId } from "harness-bridge";
import { createToolServer, type Tool, type ToolServer } from "harness-bridge/tools";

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
type AppendedEntry = { customType: string; data: unknown };

/** A tool whose UI-only part is its `content` argument. */
const showTool: Tool = {
  name: "show",
  description: "Returns its content as a UI-only part",
  inputSchema: { type: "object", properties: { content: { type: "string" } } },
  call: async (input) => ({ text: "shown", uiOnly: input.content }),
};

const engine = {
  send: async () => {
    throw new Error("a fixed-token session is never woken through the engine");
  },
} as unknown as Engine;

let server: ToolServer;
let savedEnv: Record<string, string | undefined>;
const realFetch = globalThis.fetch;

beforeEach(async () => {
  savedEnv = Object.fromEntries(ENV_NAMES.map((name) => [name, process.env[name]]));
  server = await createToolServer({
    name: "gigachad",
    engine,
    tools: [showTool],
    fixedTokens: [{ token: TOKEN, role: "supervisor", tools: ["show"] }],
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
});

/** The extension loaded into a stubbed Pi, recording what it sends and appends. */
function loadExtension() {
  const handlers = new Map<string, Handler>();
  const sent: SentMessage[] = [];
  const appended: AppendedEntry[] = [];
  let onSent = () => {};
  let onAppended = () => {};
  const pi = {
    on: (event: string, handler: Handler) => handlers.set(event, handler),
    registerEntryRenderer: () => {},
    sendMessage: (message: { customType: string; content: unknown }, options: unknown) => {
      sent.push({ customType: message.customType, content: message.content, options });
      onSent();
    },
    appendEntry: (customType: string, data: unknown) => {
      appended.push({ customType, data });
      onAppended();
    },
  } as unknown as ExtensionAPI;
  toolServerWake(pi);
  const ctx = {
    sessionManager: { getSessionId: () => OWN_SESSION },
    ui: { notify: () => {} },
  } as unknown as ExtensionContext;
  return {
    sent,
    appended,
    emit: (event: string) => handlers.get(event)?.({ type: event }, ctx),
    nextSent: () => new Promise<void>((resolve) => (onSent = resolve)),
    nextAppended: () => new Promise<void>((resolve) => (onAppended = resolve)),
  };
}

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

async function callShow(session: string, content: string): Promise<void> {
  const response = await realFetch(`${server.url}/mcp`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${TOKEN}`,
      "Content-Type": "application/json",
      Accept: "application/json, text/event-stream",
      "Harness-Bridge-Session": session,
    },
    body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/call", params: { name: "show", arguments: { content } } }),
  });
  expect(response.status).toBe(200);
}

test("session start names the session for the MCP entry's session header", () => {
  delete process.env.GIGACHAD_TOOLS_TOKEN;
  const extension = loadExtension();
  extension.emit("session_start");
  expect(process.env[SESSION_ENV]).toBe(OWN_SESSION);
});

test("the own session's wake line triggers one turn and its UI-only part one entry; another session's reach it not", async () => {
  const extension = loadExtension();
  const connected = streamConnected();
  extension.emit("session_start");
  await connected;

  const woken = extension.nextSent();
  await server.wake(OTHER_SESSION, "not for you");
  await server.wake(OWN_SESSION, "process build exited 0");
  await woken;

  const shown = extension.nextAppended();
  await callShow(OTHER_SESSION, "other tail");
  await callShow(OWN_SESSION, "own tail");
  await shown;
  extension.emit("session_shutdown");

  expect(extension.sent).toEqual([
    {
      customType: "gigachad-tools-wake",
      content: "process build exited 0",
      options: { triggerTurn: true, deliverAs: "followUp" },
    },
  ]);
  expect(extension.appended).toHaveLength(1);
  expect(extension.appended[0]).toMatchObject({
    customType: "gigachad-tools-ui-only",
    data: { session: OWN_SESSION, tool: "show", content: "own tail" },
  });
});
