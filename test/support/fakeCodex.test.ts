// The fake Codex app-server's scenario builders on the fork's real server: each makes the `codex-bare` turn its
// description states, as the fork stores it, and nothing is left running afterwards.
// The MCP client steps run the fake standalone (no fork) against a stub of contract `tool-server`'s `POST /mcp`.
// Sessions and turns go through `connectT3`; the stored thread through the wire client. One server for the file,
// stopped by its last test.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import type { Engine, HarnessId, ModelId, SessionId, TurnId } from "harness-bridge";
import { connectT3 } from "harness-bridge/t3";

import { decodeTurnId } from "../../src/t3/mapping";
import { openWire, type Wire } from "../../src/t3/wire";
import {
  busy,
  callServerTool,
  fail,
  FAKE_CODEX_MODEL,
  FAKE_CODEX_REPLY_PREFIX,
  listServerTools,
  loadedDefinition,
  reasoning,
  reply,
  slowReply,
  toolCall,
  writeFakeCodexLauncher,
  writeFile,
} from "./fakeCodex";
import { isProcessAlive, startT3Server, type T3Server } from "./t3Server";

const SERVER_START_TIMEOUT_MS = 90_000;
const TURN_TIMEOUT_MS = 30_000;
const HARNESS = "codex-bare" as HarnessId;
const EMPTY_AGENT = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const PGREP_NO_MATCH_EXIT_CODE = 1;

const execFileAsync = promisify(execFile);

/** The fields of a stored turn item this test reads. */
type StoredItem = {
  runId: string;
  ordinal: number;
  type: string;
  status: string;
  text?: string;
  fileName?: string;
};
type StoredThread = { runs: { id: string; status: string }[]; turnItems: StoredItem[] };

let root: string;
let fakeCodexDirectory: string;
let server: T3Server;
let engine: Engine;
let wire: Wire;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "harness-bridge-fake-codex-"));
  fakeCodexDirectory = join(root, "fake-codex");
  await mkdir(fakeCodexDirectory);
  const binaryPath = await writeFakeCodexLauncher(fakeCodexDirectory);
  server = await startT3Server({ providerConfig: { [HARNESS]: { binaryPath } } });
  engine = await connectT3(server);
  wire = await openWire(server);
}, SERVER_START_TIMEOUT_MS);

afterAll(async () => {
  wire?.close();
  await engine?.close();
  await server?.stop();
  if (root) await rm(root, { recursive: true, force: true });
});

/** Sends `message` as the first turn of a new session in a fresh workspace. */
async function startTurn(message: string): Promise<{ session: SessionId; turn: TurnId; workspace: string }> {
  const workspace = await mkdtemp(join(root, "workspace-"));
  await execFileAsync("git", ["init", "--quiet"], { cwd: workspace });
  const { id: session } = await engine.createSession({
    agent: EMPTY_AGENT,
    harness: HARNESS,
    model: FAKE_CODEX_MODEL.model as ModelId,
    workspace,
  });
  const turn = await engine.send(session, { message: [{ type: "text", text: message }] });
  return { session, turn, workspace };
}

/** The turn's items as the fork stored them, in order, without the user's message. */
async function storedItemsOf(turn: TurnId): Promise<StoredItem[]> {
  const { threadId, runId } = decodeTurnId(turn);
  const thread = await wire.call<StoredThread>("orchestration.getThreadProjection", {
    threadId,
    fields: ["runs", "turnItems"],
  });
  return thread.turnItems
    .filter((item) => item.runId === runId && item.type !== "user_message")
    .sort((first, second) => first.ordinal - second.ordinal);
}

/** Type, status and text of each stored item, the fields that tell the scenarios apart. */
async function storedSummaryOf(turn: TurnId): Promise<Pick<StoredItem, "type" | "status" | "text">[]> {
  const items = await storedItemsOf(turn);
  return items.map(({ type, status, text }) => ({ type, status, text }));
}

test("codex-bare is listed with the fake model", async () => {
  const harnesses = await engine.harnesses();
  const codex = harnesses.find((harness) => harness.id === HARNESS);
  expect(codex?.models.map((model) => model.id)).toContain(FAKE_CODEX_MODEL.model as ModelId);
});

test("a message without directives completes with the echo reply", async () => {
  const { turn } = await startTurn("hello");

  expect((await engine.awaitTurn(turn)).status).toBe("completed");
  expect(await storedSummaryOf(turn)).toEqual([
    { type: "assistant_message", status: "completed", text: `${FAKE_CODEX_REPLY_PREFIX}hello` },
  ]);
}, TURN_TIMEOUT_MS);

test("reply completes with exactly its text, and with no assistant message when empty", async () => {
  const { turn } = await startTurn(reply("exact text"));
  const { turn: emptyTurn } = await startTurn(reply(""));

  expect((await engine.awaitTurn(turn)).status).toBe("completed");
  expect(await storedSummaryOf(turn)).toEqual([
    { type: "assistant_message", status: "completed", text: "exact text" },
  ]);
  expect((await engine.awaitTurn(emptyTurn)).status).toBe("completed");
  expect(await storedSummaryOf(emptyTurn)).toEqual([]);
}, TURN_TIMEOUT_MS);

test("slowReply keeps the turn running between deltas and completes with the whole text", async () => {
  const { session, turn } = await startTurn(slowReply());

  expect((await engine.getSession(session)).status).toBe("running");
  expect((await engine.awaitTurn(turn)).status).toBe("completed");
  expect(await storedSummaryOf(turn)).toEqual([
    { type: "assistant_message", status: "completed", text: "one\n\ntwo\n\nthree" },
  ]);
}, TURN_TIMEOUT_MS);

test("reasoning is stored before the assistant text", async () => {
  const { turn } = await startTurn(reasoning());

  expect((await engine.awaitTurn(turn)).status).toBe("completed");
  expect(await storedSummaryOf(turn)).toEqual([
    { type: "reasoning", status: "completed", text: "thinking it over" },
    { type: "assistant_message", status: "completed", text: "done" },
  ]);
}, TURN_TIMEOUT_MS);

test("toolCall is stored as a completed command, and as a failed one when it fails", async () => {
  const { turn } = await startTurn(toolCall());
  const { turn: failingTurn } = await startTurn(toolCall({ fails: true }));

  expect((await engine.awaitTurn(turn)).status).toBe("completed");
  expect((await storedItemsOf(turn)).map(({ type, status }) => ({ type, status }))).toEqual([
    { type: "command_execution", status: "completed" },
  ]);
  expect((await engine.awaitTurn(failingTurn)).status).toBe("completed");
  expect((await storedItemsOf(failingTurn)).map(({ type, status }) => ({ type, status }))).toEqual([
    { type: "command_execution", status: "failed" },
  ]);
}, TURN_TIMEOUT_MS);

test("writeFile writes the file into the workspace and is stored as a file change", async () => {
  const { turn, workspace } = await startTurn(writeFile("notes/hello.txt", "hello from the fake\n"));

  expect((await engine.awaitTurn(turn)).status).toBe("completed");
  expect(await readFile(join(workspace, "notes/hello.txt"), "utf8")).toBe("hello from the fake\n");
  const items = await storedItemsOf(turn);
  expect(items.map(({ type, status }) => ({ type, status }))).toEqual([{ type: "file_change", status: "completed" }]);
}, TURN_TIMEOUT_MS);

test("fail ends the turn failed with reason error", async () => {
  const { turn } = await startTurn(fail());

  expect(await engine.awaitTurn(turn)).toMatchObject({ status: "failed", reason: "error" });
}, TURN_TIMEOUT_MS);

test("busy keeps the turn running until it is interrupted", async () => {
  const { session, turn } = await startTurn(busy());
  await Bun.sleep(1_000);
  expect((await engine.getSession(session)).status).toBe("running");

  await engine.interrupt(session);

  expect(await engine.awaitTurn(turn)).toEqual({ status: "interrupted" });
}, TURN_TIMEOUT_MS);

test("loadedDefinition answers LoadedDefinition JSON: an empty definition loads no tools and no instructions", async () => {
  const { turn } = await startTurn(loadedDefinition());

  expect((await engine.awaitTurn(turn)).status).toBe("completed");
  const [message] = await storedItemsOf(turn);
  expect(JSON.parse(message?.text ?? "")).toEqual({ tools: [], instructions: "" });
}, TURN_TIMEOUT_MS);

type StubMcpRequest = { authorization: string | null; method: string; params?: { name?: string; arguments?: unknown } };
/** The fields of the fake's notifications the standalone test reads. */
type CodexNotification = { method: string; params: { item?: { type: string } & Record<string, unknown> } };

const STUB_TOOL_NAMES = ["echo", "broken"];

/**
 * A fake of contract `tool-server`'s `POST /mcp`: tools `echo` and `broken`, the latter answers a JSON-RPC error.
 * `tools/list` answers as `text/event-stream`, every other request as `application/json`.
 */
function startStubMcpServer() {
  const received: StubMcpRequest[] = [];
  const stub = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    async fetch(request) {
      const message = (await request.json()) as Omit<StubMcpRequest, "authorization"> & { id?: string };
      received.push({ authorization: request.headers.get("authorization"), method: message.method, params: message.params });
      if (message.id === undefined) return new Response(null, { status: 202 });
      const answer = (body: object) => Response.json({ jsonrpc: "2.0", id: message.id, ...body });
      const answerAsEventStream = (body: object) =>
        new Response(`event: message\ndata: ${JSON.stringify({ jsonrpc: "2.0", id: message.id, ...body })}\n\n`, {
          headers: { "Content-Type": "text/event-stream" },
        });
      switch (message.method) {
        case "initialize":
          return answer({ result: { protocolVersion: "2025-06-18", capabilities: { tools: {} }, serverInfo: { name: "stub" } } });
        case "tools/list": {
          const tools = STUB_TOOL_NAMES.map((name) => ({ name, description: name, inputSchema: { type: "object" } }));
          return answerAsEventStream({ result: { tools } });
        }
        case "tools/call": {
          if (message.params?.name === "broken") return answer({ error: { code: -32602, message: "tool broken refused" } });
          const text = `echoed ${JSON.stringify(message.params?.arguments)}`;
          return answer({ result: { content: [{ type: "text", text }], isError: false } });
        }
        default:
          return answer({ error: { code: -32601, message: "unknown method" } });
      }
    },
  });
  return { url: `http://127.0.0.1:${stub.port}/mcp`, received, stop: () => stub.stop(true) };
}

/** Runs the fake as its own process, starts a thread with `config`, plays `message` as one turn and answers its notifications. */
async function playStandalone(config: Record<string, unknown>, message: string): Promise<CodexNotification[]> {
  const fake = Bun.spawn([process.execPath, join(import.meta.dir, "fakeCodex.ts"), "app-server"], {
    stdin: "pipe",
    stdout: "pipe",
  });
  const send = (id: number, method: string, params: object) => {
    fake.stdin.write(`${JSON.stringify({ id, method, params })}\n`);
    fake.stdin.flush();
  };
  send(1, "thread/start", { cwd: root, config });
  const notifications: CodexNotification[] = [];
  let buffered = "";
  for await (const chunk of fake.stdout.pipeThrough(new TextDecoderStream())) {
    buffered += chunk;
    const lines = buffered.split("\n");
    buffered = lines.pop()!;
    for (const line of lines) {
      const record = JSON.parse(line) as { id?: number; result?: { thread: { id: string } } } & CodexNotification;
      if (record.id === 1) send(2, "turn/start", { threadId: record.result!.thread.id, input: [{ type: "text", text: message }] });
      if (record.method !== undefined) notifications.push(record);
    }
    if (notifications.some((notification) => notification.method === "turn/completed")) break;
  }
  fake.stdin.end();
  await fake.exited;
  return notifications;
}

/** The items of the turn's `item/completed` notifications, in order. */
function completedItemsOf(notifications: CodexNotification[]) {
  return notifications.filter((notification) => notification.method === "item/completed").map(({ params }) => params.item!);
}

test("standalone, the fake acts as Codex's MCP client on the mcp_servers entry of its thread config", async () => {
  const stub = startStubMcpServer();
  // The shape the fork's `codexBare.ts` puts into the thread request for an HTTP server.
  const config = { "mcp_servers.kit": { url: stub.url, http_headers: { Authorization: "Bearer to$ken" } } };
  try {
    const listed = await playStandalone(config, listServerTools("kit"));
    const called = await playStandalone(
      config,
      [callServerTool("kit", "echo", { word: "hi" }), callServerTool("kit", "broken", {})].join("\n"),
    );

    expect(completedItemsOf(listed)).toMatchObject([{ type: "agentMessage", text: JSON.stringify(STUB_TOOL_NAMES) }]);
    expect(completedItemsOf(called)).toMatchObject([
      {
        type: "mcpToolCall",
        server: "kit",
        tool: "echo",
        arguments: { word: "hi" },
        status: "completed",
        result: { content: [{ type: "text", text: 'echoed {"word":"hi"}' }] },
        error: null,
      },
      { type: "mcpToolCall", tool: "broken", status: "failed", result: null, error: { message: "tool broken refused" } },
    ]);
    const echoCall = stub.received.find((request) => request.method === "tools/call");
    expect(echoCall).toEqual({
      authorization: "Bearer to$ken",
      method: "tools/call",
      params: { name: "echo", arguments: { word: "hi" } },
    });
  } finally {
    stub.stop();
  }
}, TURN_TIMEOUT_MS);

test("after the server stops, no server or fake Codex process is left", async () => {
  wire.close();
  await engine.close();
  await server.stop();
  expect(isProcessAlive(-server.pid)).toBe(false);
  expect(await processesRunningFrom(fakeCodexDirectory)).toEqual([]);
});

/** PIDs whose command line names `directory`. */
async function processesRunningFrom(directory: string): Promise<string[]> {
  const { stdout } = await execFileAsync("pgrep", ["-f", directory]).catch((error: { code?: number }) => {
    if (error.code === PGREP_NO_MATCH_EXIT_CODE) return { stdout: "" };
    throw error;
  });
  return stdout.split("\n").filter((line) => line.length > 0);
}
