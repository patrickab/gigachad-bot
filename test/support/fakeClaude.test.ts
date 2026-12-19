// The fake Claude CLI's scenarios on the fork's real `claude-bare` instance: each builder's message makes the turn its
// description states, as `connectT3` reports it (turn result and typed transcript items).
// One server for the file, stopped by its last test, which also proves no fake process outlives it.
// The MCP client steps run the fake standalone (no fork) against a stub of contract `tool-server`'s `POST /mcp`.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import type { Engine, HarnessId, ModelId, SessionId, TranscriptItem, TurnId } from "harness-bridge";
import { connectT3 } from "harness-bridge/t3";

import {
  busy,
  callServerTool,
  fail,
  FAKE_CLAUDE_MODEL,
  FAKE_CLAUDE_REPLY_PREFIX,
  listServerTools,
  loadedDefinition,
  reasoning,
  reply,
  slowReply,
  toolCall,
  writeFakeClaudeLauncher,
  writeFile,
} from "./fakeClaude";
import { isProcessAlive, startT3Server, type T3Server } from "./t3Server";

const SERVER_START_TIMEOUT_MS = 90_000;
const TURN_TIMEOUT_MS = 30_000;
const HARNESS = "claude-bare" as HarnessId;
const EMPTY_AGENT = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const PGREP_NO_MATCH_EXIT_CODE = 1;

const execFileAsync = promisify(execFile);

let root: string;
let fakeClaudeDirectory: string;
let server: T3Server;
let engine: Engine;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "harness-bridge-fake-claude-"));
  fakeClaudeDirectory = join(root, "fake-claude");
  await mkdir(fakeClaudeDirectory);
  const binaryPath = await writeFakeClaudeLauncher(fakeClaudeDirectory);
  server = await startT3Server({ providerConfig: { [HARNESS]: { binaryPath } } });
  engine = await connectT3(server);
}, SERVER_START_TIMEOUT_MS);

afterAll(async () => {
  await engine?.close();
  await server?.stop();
  if (root) await rm(root, { recursive: true, force: true });
});

/** Sends `message` as the first turn of a new session in a fresh git workspace. */
async function startTurn(message: string): Promise<{ session: SessionId; turn: TurnId; workspace: string }> {
  const workspace = await mkdtemp(join(root, "workspace-"));
  await execFileAsync("git", ["init", "--quiet"], { cwd: workspace });
  const { id: session } = await engine.createSession({
    agent: EMPTY_AGENT,
    harness: HARNESS,
    model: FAKE_CLAUDE_MODEL as ModelId,
    workspace,
  });
  const turn = await engine.send(session, { message: [{ type: "text", text: message }] });
  return { session, turn, workspace };
}

type TypedItem = Exclude<TranscriptItem, { type: "native" | "user" }>;

/** The turn's typed items after the user's message, without the ids and times the fork assigns. */
async function typedItemsOf(session: SessionId, turn: TurnId): Promise<Record<string, unknown>[]> {
  const { items } = await engine.transcript(session);
  const typedItems = items.filter(
    (item): item is TranscriptItem & TypedItem => item.turn === turn && item.type !== "native" && item.type !== "user",
  );
  return typedItems.map(({ id: _id, turn: _turn, at: _at, ...item }) =>
    "callId" in item ? { ...item, callId: "<call>" } : item,
  );
}

test("the harness is listed with the fake's model", async () => {
  const harness = (await engine.harnesses()).find((candidate) => candidate.id === HARNESS);
  expect(harness?.models.map((model) => model.id)).toContain(FAKE_CLAUDE_MODEL as ModelId);
});

test("a message without directives completes with the echo reply", async () => {
  const { session, turn } = await startTurn("hello fake");

  expect(await engine.awaitTurn(turn)).toEqual({ status: "completed", usage: null });
  expect(await typedItemsOf(session, turn)).toEqual([
    { type: "assistant", text: `${FAKE_CLAUDE_REPLY_PREFIX}hello fake` },
  ]);
}, TURN_TIMEOUT_MS);

test("reply completes with exactly its text, and with no assistant message for the empty text", async () => {
  const replied = await startTurn(reply("exactly this"));
  const silent = await startTurn(reply(""));

  expect((await engine.awaitTurn(replied.turn)).status).toBe("completed");
  expect(await typedItemsOf(replied.session, replied.turn)).toEqual([{ type: "assistant", text: "exactly this" }]);
  expect((await engine.awaitTurn(silent.turn)).status).toBe("completed");
  expect(await typedItemsOf(silent.session, silent.turn)).toEqual([]);
}, TURN_TIMEOUT_MS);

test("a slow reply keeps the turn running while it streams, then completes with the whole text", async () => {
  const { session, turn } = await startTurn(slowReply());

  expect((await engine.getSession(session)).status).toBe("running");
  expect((await engine.awaitTurn(turn)).status).toBe("completed");
  expect(await typedItemsOf(session, turn)).toEqual([{ type: "assistant", text: "one\n\ntwo\n\nthree" }]);
}, TURN_TIMEOUT_MS);

test("reasoning completes with a reasoning item before the assistant text", async () => {
  const { session, turn } = await startTurn(reasoning());

  expect((await engine.awaitTurn(turn)).status).toBe("completed");
  expect(await typedItemsOf(session, turn)).toEqual([
    { type: "reasoning", text: "thinking it over" },
    { type: "assistant", text: "answer" },
  ]);
}, TURN_TIMEOUT_MS);

test.each([
  { fails: false, output: "found" },
  { fails: true, output: "lookup failed" },
])("a tool call with fails=$fails completes with the call and its result", async ({ fails, output }) => {
  const { session, turn } = await startTurn(toolCall({ fails }));

  expect((await engine.awaitTurn(turn)).status).toBe("completed");
  expect(await typedItemsOf(session, turn)).toEqual([
    { type: "tool_call", callId: "<call>", name: "lookup", input: { query: "fake" } },
    { type: "tool_result", callId: "<call>", output, isError: fails },
    { type: "assistant", text: "done" },
  ]);
}, TURN_TIMEOUT_MS);

test("writeFile writes the file into the session's workspace and completes", async () => {
  const { turn, workspace } = await startTurn(writeFile("notes/hello.txt", "hello from the fake\n"));

  expect((await engine.awaitTurn(turn)).status).toBe("completed");
  expect(await readFile(join(workspace, "notes/hello.txt"), "utf8")).toBe("hello from the fake\n");
}, TURN_TIMEOUT_MS);

test("fail ends the turn failed with reason error", async () => {
  const { turn } = await startTurn(fail());

  expect(await engine.awaitTurn(turn)).toMatchObject({ status: "failed", reason: "error" });
}, TURN_TIMEOUT_MS);

test("busy keeps the turn running until it is interrupted", async () => {
  const { session, turn } = await startTurn(busy());

  expect((await engine.getSession(session)).status).toBe("running");
  await engine.interrupt(session);

  expect(await engine.awaitTurn(turn)).toEqual({ status: "interrupted" });
}, TURN_TIMEOUT_MS);

test("loadedDefinition answers the JSON of what the empty definition started the harness with", async () => {
  const { session, turn } = await startTurn(loadedDefinition());

  expect((await engine.awaitTurn(turn)).status).toBe("completed");
  const [answer] = await typedItemsOf(session, turn);
  expect(answer?.type).toBe("assistant");
  expect(JSON.parse(String(answer?.text))).toEqual({ tools: [], instructions: "" });
}, TURN_TIMEOUT_MS);

type StubMcpRequest = { authorization: string | null; method: string; params?: { name?: string; arguments?: unknown } };
/** The fields of the fake's output records the standalone test reads. */
type ClaudeOutputRecord = { type: string; result?: string; message?: { content: Record<string, unknown>[] } };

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
      switch (message.method) {
        case "initialize":
          return answer({ result: { protocolVersion: "2025-06-18", capabilities: { tools: {} }, serverInfo: { name: "stub" } } });
        case "tools/list": {
          const tools = STUB_TOOL_NAMES.map((name) => ({ name, description: name, inputSchema: { type: "object" } }));
          const data = JSON.stringify({ jsonrpc: "2.0", id: message.id, result: { tools } });
          return new Response(`event: message\ndata: ${data}\n\n`, { headers: { "Content-Type": "text/event-stream" } });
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

/** Runs the fake as its own process with `mcpConfig`, plays `message` as one turn and answers its records. */
async function playStandalone(mcpConfig: object, message: string): Promise<ClaudeOutputRecord[]> {
  const fakeClaudePath = join(import.meta.dir, "fakeClaude.ts");
  const fake = Bun.spawn([process.execPath, fakeClaudePath, "--mcp-config", JSON.stringify(mcpConfig)], {
    cwd: root,
    stdin: "pipe",
    stdout: "pipe",
  });
  const userRecord = { type: "user", message: { role: "user", content: [{ type: "text", text: message }] } };
  fake.stdin.write(`${JSON.stringify(userRecord)}\n`);
  fake.stdin.flush();
  const records: ClaudeOutputRecord[] = [];
  let buffered = "";
  for await (const chunk of fake.stdout.pipeThrough(new TextDecoderStream())) {
    buffered += chunk;
    const lines = buffered.split("\n");
    buffered = lines.pop()!;
    records.push(...lines.map((line) => JSON.parse(line) as ClaudeOutputRecord));
    if (records.some((record) => record.type === "result")) break;
  }
  fake.stdin.end();
  await fake.exited;
  return records;
}

/** Every block of `type` in the assistant and user messages of `records`, in order. */
function blocksOf(records: ClaudeOutputRecord[], type: string): Record<string, unknown>[] {
  return records.flatMap((record) => record.message?.content.filter((block) => block.type === type) ?? []);
}

test("standalone, the fake acts as Claude Code's MCP client on the HTTP entry of its --mcp-config", async () => {
  const stub = startStubMcpServer();
  // The shape the fork's `claudeMcpServers` hands the Agent SDK, which passes it on as `--mcp-config`.
  const mcpConfig = { mcpServers: { kit: { type: "http", url: stub.url, headers: { Authorization: "Bearer token" } } } };
  try {
    const listed = await playStandalone(mcpConfig, listServerTools("kit"));
    const called = await playStandalone(
      mcpConfig,
      callServerTool("kit", "echo", { word: "hi" }) + callServerTool("kit", "broken", {}),
    );

    expect(listed.at(-1)).toMatchObject({ type: "result", subtype: "success", result: JSON.stringify(STUB_TOOL_NAMES) });
    const toolUses = blocksOf(called, "tool_use").map(({ name, input }) => ({ name, input }));
    expect(toolUses).toEqual([
      { name: "mcp__kit__echo", input: { word: "hi" } },
      { name: "mcp__kit__broken", input: {} },
    ]);
    const toolResults = blocksOf(called, "tool_result").map(({ content, is_error }) => ({ content, is_error }));
    expect(toolResults).toEqual([
      { content: 'echoed {"word":"hi"}', is_error: false },
      { content: "tool broken refused", is_error: true },
    ]);
    const echoCall = stub.received.find((request) => request.method === "tools/call");
    expect(echoCall).toEqual({
      authorization: "Bearer token",
      method: "tools/call",
      params: { name: "echo", arguments: { word: "hi" } },
    });
    expect(called.at(-1)).toMatchObject({ type: "result", subtype: "success" });
  } finally {
    stub.stop();
  }
}, TURN_TIMEOUT_MS);

test("after the server stops, no server or fake Claude process is left", async () => {
  await engine.close();
  await server.stop();
  expect(isProcessAlive(-server.pid)).toBe(false);
  expect(await processesRunningFrom(fakeClaudeDirectory)).toEqual([]);
});

/** PIDs whose command line names `directory`. */
async function processesRunningFrom(directory: string): Promise<string[]> {
  const { stdout } = await execFileAsync("pgrep", ["-f", directory]).catch((error: { code?: number }) => {
    if (error.code === PGREP_NO_MATCH_EXIT_CODE) return { stdout: "" };
    throw error;
  });
  return stdout.split("\n").filter((line) => line.length > 0);
}
