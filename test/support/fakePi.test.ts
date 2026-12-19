// The fake Pi CLI's scripted turns on the fork's real server: each directive reaches the fork's stored thread
// as the real Pi's records would, and a prompt without directives still gets the echo reply.
// Its session file is checked on the fake alone, spoken to over its RPC stdin and stdout without the server.
// Sessions and turns go through `connectT3`; the stored thread, the live stream and the interrupt command through
// the wire client. One server for the file, stopped by its last test.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import type { AgentDefinition, Engine, HarnessId, ModelId, SessionId, TurnId } from "harness-bridge";
import type { LoadedDefinition } from "harness-bridge/conformance";
import { connectT3 } from "harness-bridge/t3";

import { decodeTurnId } from "../../src/t3/mapping";
import { openWire, type Wire } from "../../src/t3/wire";
import {
  busyUntilAborted,
  failingTurn,
  FAKE_BASE_CONTEXT_TOKENS,
  FAKE_CONTEXT_TOKENS_PER_TURN,
  FAKE_PI_MODEL,
  FAKE_PI_REPLY_PREFIX,
  fakePiPrompt,
  loadedDefinition,
  reasoning,
  reply,
  revealPrompt,
  revealSteer,
  streamedText,
  toolCall,
  writeFakePiLauncher,
  writeFileToolCall,
  writeNativePiSession,
} from "./fakePi";
import { isProcessAlive, startT3Server, type T3Server } from "./t3Server";

const SERVER_START_TIMEOUT_MS = 90_000;
const TURN_TIMEOUT_MS = 30_000;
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
  toolName?: string;
  input?: unknown;
  fileName?: string;
};
type StoredThread = { runs: { id: string; status: string }[]; turnItems: StoredItem[] };

let root: string;
let fakePiDirectory: string;
let server: T3Server;
let engine: Engine;
let wire: Wire;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "harness-bridge-fake-pi-"));
  fakePiDirectory = join(root, "fake-pi");
  await mkdir(fakePiDirectory);
  const binaryPath = await writeFakePiLauncher(fakePiDirectory);
  server = await startT3Server({ providerConfig: { "pi-bare": { binaryPath } } });
  engine = await connectT3(server);
  wire = await openWire(server);
}, SERVER_START_TIMEOUT_MS);

afterAll(async () => {
  wire?.close();
  await engine?.close();
  await server?.stop();
  if (root) await rm(root, { recursive: true, force: true });
});

/** Sends `prompt` as the first turn of a new session in a fresh workspace. */
async function startTurn(
  prompt: string,
  agent: AgentDefinition = EMPTY_AGENT,
): Promise<{ session: SessionId; turn: TurnId; workspace: string }> {
  const workspace = await mkdtemp(join(root, "workspace-"));
  await execFileAsync("git", ["init", "--quiet"], { cwd: workspace });
  const { id: session } = await engine.createSession({
    agent,
    harness: "pi-bare" as HarnessId,
    model: `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId,
    workspace,
  });
  const turn = await engine.send(session, { message: [{ type: "text", text: prompt }] });
  return { session, turn, workspace };
}

/** The turn's items as the fork stored them, in order, without the user's message. */
async function storedItemsOf(turn: TurnId): Promise<StoredItem[]> {
  const { threadId, runId } = decodeTurnId(turn);
  const thread = await storedThread(threadId);
  return thread.turnItems
    .filter((item) => item.runId === runId && item.type !== "user_message")
    .sort((first, second) => first.ordinal - second.ordinal);
}

async function storedRunStatus(turn: TurnId): Promise<string | undefined> {
  const { threadId, runId } = decodeTurnId(turn);
  const thread = await storedThread(threadId);
  return thread.runs.find((run) => run.id === runId)?.status;
}

function storedThread(threadId: string): Promise<StoredThread> {
  return wire.call<StoredThread>("orchestration.getThreadProjection", { threadId, fields: ["runs", "turnItems"] });
}

test("a prompt without directives completes with the echo reply", async () => {
  const prompt = "hello fake";
  const { turn } = await startTurn(prompt);

  expect(await engine.awaitTurn(turn)).toEqual({ status: "completed", usage: null });
  const items = await storedItemsOf(turn);
  expect(items.map(({ type, status, text }) => ({ type, status, text }))).toEqual([
    { type: "assistant_message", status: "completed", text: `${FAKE_PI_REPLY_PREFIX}${prompt}` },
  ]);
}, TURN_TIMEOUT_MS);

test("streamed text keeps the turn running between deltas and is stored as the whole text", async () => {
  const chunks = ["one ", "two ", "three"];
  const { session, turn } = await startTurn(streamedText(chunks, { pauseMs: 400 }));

  expect((await engine.getSession(session)).status).toBe("running");
  expect(await engine.awaitTurn(turn)).toEqual({ status: "completed", usage: null });
  const items = await storedItemsOf(turn);
  expect(items.map(({ type, text }) => ({ type, text }))).toEqual([
    { type: "assistant_message", text: chunks.join("") },
  ]);
}, TURN_TIMEOUT_MS);

test("a reasoning block is stored before the text", async () => {
  const { turn } = await startTurn(fakePiPrompt(reasoning("thinking it over"), streamedText(["answer"])));

  await engine.awaitTurn(turn);
  const items = await storedItemsOf(turn);
  expect(items.map(({ type, status, text }) => ({ type, status, text }))).toEqual([
    { type: "reasoning", status: "completed", text: "thinking it over" },
    { type: "assistant_message", status: "completed", text: "answer" },
  ]);
}, TURN_TIMEOUT_MS);

test("a successful and a failed tool call are stored as tool items with their status", async () => {
  const { turn } = await startTurn(
    fakePiPrompt(
      toolCall({ name: "lookup", input: { query: "first" }, output: "found" }),
      toolCall({ name: "lookup", input: { query: "second" }, output: "not found", isError: true }),
    ),
  );

  expect(await engine.awaitTurn(turn)).toEqual({ status: "completed", usage: null });
  const items = await storedItemsOf(turn);
  expect(items.map(({ type, status, toolName, input }) => ({ type, status, toolName, input }))).toEqual([
    { type: "dynamic_tool", status: "completed", toolName: "lookup", input: { query: "first" } },
    { type: "dynamic_tool", status: "failed", toolName: "lookup", input: { query: "second" } },
  ]);
}, TURN_TIMEOUT_MS);

test("a file-writing tool call writes the file into the workspace and is stored as a file change", async () => {
  const { turn, workspace } = await startTurn(writeFileToolCall("notes/hello.txt", "hello from the fake\n"));

  await engine.awaitTurn(turn);
  expect(await readFile(join(workspace, "notes/hello.txt"), "utf8")).toBe("hello from the fake\n");
  const items = await storedItemsOf(turn);
  expect(items.map(({ type, status, fileName }) => ({ type, status, fileName }))).toEqual([
    { type: "file_change", status: "completed", fileName: "notes/hello.txt" },
  ]);
}, TURN_TIMEOUT_MS);

test("a failing turn ends its run as failed", async () => {
  const { turn } = await startTurn(failingTurn("the model broke"));

  expect((await engine.awaitTurn(turn)).status).toBe("failed");
  expect(await storedRunStatus(turn)).toBe("failed");
}, TURN_TIMEOUT_MS);

test("a busy turn stays running until the fork's interrupt command, then ends interrupted", async () => {
  const { session, turn } = await startTurn(fakePiPrompt(streamedText(["working"], { pauseMs: 0 }), busyUntilAborted()));
  await Bun.sleep(1_000);
  expect(await storedRunStatus(turn)).toBe("running");

  const { runId } = decodeTurnId(turn);
  await wire.call("orchestration.dispatchCommand", {
    type: "run.interrupt",
    commandId: crypto.randomUUID(),
    threadId: session,
    runId,
  });

  expect(await engine.awaitTurn(turn)).toEqual({ status: "interrupted" });
  expect(await storedRunStatus(turn)).toBe("interrupted");
}, TURN_TIMEOUT_MS);

test("the session's context usage grows with every turn played", async () => {
  const { session, turn } = await startTurn("first");
  await engine.awaitTurn(turn);
  await engine.awaitTurn(await engine.send(session, { message: [{ type: "text", text: "second" }] }));

  type ProviderTurns = { providerTurns: { ordinal: number; tokenUsage?: { usedTokens: number; maxTokens: number } }[] };
  const { providerTurns } = await wire.call<ProviderTurns>("orchestration.getThreadProjection", {
    threadId: session,
    fields: ["providerTurns"],
  });
  const turnsInOrder = providerTurns.sort((first, second) => first.ordinal - second.ordinal);
  const usedTokens = turnsInOrder.map((providerTurn) => providerTurn.tokenUsage?.usedTokens);
  expect(usedTokens).toEqual([
    FAKE_BASE_CONTEXT_TOKENS + FAKE_CONTEXT_TOKENS_PER_TURN,
    FAKE_BASE_CONTEXT_TOKENS + 2 * FAKE_CONTEXT_TOKENS_PER_TURN,
  ]);
}, TURN_TIMEOUT_MS);

test("reply completes with exactly its text, and with no assistant message for the empty text", async () => {
  const replyText = "exactly this";
  const { turn } = await startTurn(fakePiPrompt(reply(replyText), "trailing instructions the fake ignores"));
  const { turn: emptyTurn } = await startTurn(reply(""));

  expect(await engine.awaitTurn(turn)).toEqual({ status: "completed", usage: null });
  expect(await engine.awaitTurn(emptyTurn)).toEqual({ status: "completed", usage: null });
  // The fork adds a `checkpoint` item in a git workspace; only the assistant messages matter here.
  const assistantTextsOf = async (ofTurn: TurnId) =>
    (await storedItemsOf(ofTurn)).filter((item) => item.type === "assistant_message").map((item) => item.text);
  expect(await assistantTextsOf(turn)).toEqual([replyText]);
  expect(await assistantTextsOf(emptyTurn)).toEqual([]);
}, TURN_TIMEOUT_MS);

test("loadedDefinition reports the tools and instructions the fork started it with", async () => {
  const skillDirectory = join(root, "skill-dir");
  await mkdir(skillDirectory);
  await writeFile(join(skillDirectory, "SKILL.md"), "---\nname: skill-marker\ndescription: A skill.\n---\nBody.\n");
  const contextFile = join(root, "context.md");
  await writeFile(contextFile, "context-file-marker\n");
  const agent: AgentDefinition = {
    systemPrompt: "system-prompt-marker",
    tools: ["read", "bash"],
    mcpServers: [{ name: "mcp-server-marker", command: "/bin/true", args: [] }],
    skills: [{ name: "skill-marker", path: skillDirectory }],
    contextFiles: [{ path: contextFile }],
  };
  const { turn } = await startTurn(loadedDefinition(), agent);
  const { turn: emptyTurn } = await startTurn(loadedDefinition());

  const loaded = await loadedDefinitionOf(turn);
  expect(loaded.tools).toEqual(["read", "bash"]);
  for (const marker of ["system-prompt-marker", "context-file-marker", "skill-marker", "mcp-server-marker"]) {
    expect(loaded.instructions).toContain(marker);
  }
  expect(await loadedDefinitionOf(emptyTurn)).toEqual({ tools: [], instructions: "" });
}, TURN_TIMEOUT_MS);

test("revealPrompt completes with the prompt the fake received", async () => {
  const { turn } = await startTurn(fakePiPrompt(revealPrompt(), "prompt-marker"));

  expect(await engine.awaitTurn(turn)).toEqual({ status: "completed", usage: null });
  expect(await assistantTextsOf(turn)).toEqual([expect.stringContaining("prompt-marker")]);
}, TURN_TIMEOUT_MS);

test("revealSteer keeps running until a steer arrives, then completes with the steer it received", async () => {
  const { session, turn } = await startTurn(revealSteer());

  await engine.send(session, { message: [{ type: "text", text: "steer-marker" }], delivery: "steer" });

  expect(await engine.awaitTurn(turn)).toEqual({ status: "completed", usage: null });
  expect(await assistantTextsOf(turn)).toEqual([expect.stringContaining("steer-marker")]);
}, TURN_TIMEOUT_MS);

/** The texts of the turn's stored assistant messages, in order. */
async function assistantTextsOf(turn: TurnId): Promise<(string | undefined)[]> {
  const items = await storedItemsOf(turn);
  return items.filter((item) => item.type === "assistant_message").map((item) => item.text);
}

async function loadedDefinitionOf(turn: TurnId): Promise<LoadedDefinition> {
  expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
  const assistantItem = (await storedItemsOf(turn)).find((item) => item.type === "assistant_message");
  return JSON.parse(assistantItem!.text!) as LoadedDefinition;
}

type PiRecord = Record<string, unknown>;

/** The fake Pi run as its own process in `cwd`, spoken to over its RPC stdin and stdout. */
class FakePiProcess {
  private readonly process: ReturnType<typeof Bun.spawn<"pipe", "pipe", "inherit">>;
  private readonly records: PiRecord[] = [];
  private readonly waiters: (() => void)[] = [];
  private requestCount = 0;

  constructor(cwd: string, argv: string[]) {
    const fakePiPath = join(import.meta.dir, "fakePi.ts");
    this.process = Bun.spawn([process.execPath, fakePiPath, "--mode", "rpc", ...argv], {
      cwd,
      stdin: "pipe",
      stdout: "pipe",
      stderr: "inherit",
    });
    void this.readRecords();
  }

  async request(record: PiRecord): Promise<PiRecord> {
    const id = `request-${++this.requestCount}`;
    this.process.stdin.write(`${JSON.stringify({ ...record, id })}\n`);
    return this.next((candidate) => candidate.type === "response" && candidate.id === id);
  }

  async sessionFile(): Promise<unknown> {
    const state = await this.request({ type: "get_state" });
    return (state.data as { sessionFile?: unknown }).sessionFile;
  }

  /** Plays `message` as a turn and resolves once it settled. */
  async playTurn(message: string): Promise<void> {
    await this.request({ type: "prompt", message });
    await this.next((candidate) => candidate.type === "agent_settled");
  }

  async stop(): Promise<void> {
    this.process.stdin.end();
    await this.process.exited;
  }

  /** The first record so far, or still to come, that `matches`; taken out of the buffer. */
  private async next(matches: (record: PiRecord) => boolean): Promise<PiRecord> {
    while (true) {
      const index = this.records.findIndex(matches);
      if (index !== -1) return this.records.splice(index, 1)[0]!;
      await new Promise<void>((resolveWait) => this.waiters.push(resolveWait));
    }
  }

  private async readRecords(): Promise<void> {
    let buffered = "";
    for await (const chunk of this.process.stdout.pipeThrough(new TextDecoderStream())) {
      buffered += chunk;
      const lines = buffered.split("\n");
      buffered = lines.pop()!;
      this.records.push(...lines.filter((line) => line.trim() !== "").map((line) => JSON.parse(line) as PiRecord));
      this.waiters.splice(0).forEach((wake) => wake());
    }
  }
}

/** The `message` entries of a Pi session file as (role, text) pairs, in order. */
async function messagesIn(sessionFile: string): Promise<{ role: string; text: string }[]> {
  const lines = (await readFile(sessionFile, "utf8")).trimEnd().split("\n");
  type MessageEntry = { type: string; message?: { role: string; content: { text: string }[] } };
  const entries = lines.map((line) => JSON.parse(line) as MessageEntry);
  return entries.flatMap((entry) =>
    entry.type === "message" && entry.message
      ? [{ role: entry.message.role, text: entry.message.content.map((part) => part.text).join("") }]
      : [],
  );
}

test("the fake reports the session file named by --session and appends a played turn to it", async () => {
  const cwd = await mkdtemp(join(root, "session-cwd-"));
  const sessionFile = await writeNativePiSession(root, cwd);
  const fakePi = new FakePiProcess(cwd, ["--session", sessionFile]);
  try {
    expect(await fakePi.sessionFile()).toBe(sessionFile);
    const messagesBefore = await messagesIn(sessionFile);

    await fakePi.playTurn(reply("appended answer"));

    expect(await messagesIn(sessionFile)).toEqual([
      ...messagesBefore,
      { role: "user", text: reply("appended answer") },
      { role: "assistant", text: "appended answer" },
    ]);
  } finally {
    await fakePi.stop();
  }
});

test("the fake reports the session file named by switch_session and appends a played turn to it", async () => {
  const cwd = await mkdtemp(join(root, "session-cwd-"));
  const sessionFile = await writeNativePiSession(root, cwd);
  const fakePi = new FakePiProcess(cwd, []);
  try {
    const switched = await fakePi.request({ type: "switch_session", sessionPath: sessionFile });
    expect(switched).toMatchObject({ success: true, data: { cancelled: false } });
    expect(await fakePi.sessionFile()).toBe(sessionFile);

    await fakePi.playTurn("after the switch");

    expect((await messagesIn(sessionFile)).slice(-2)).toEqual([
      { role: "user", text: "after the switch" },
      { role: "assistant", text: `${FAKE_PI_REPLY_PREFIX}after the switch` },
    ]);
  } finally {
    await fakePi.stop();
  }
});

test("without a named session file the fake plays turns and creates no session file", async () => {
  const cwd = await mkdtemp(join(root, "session-cwd-"));
  const fakePi = new FakePiProcess(cwd, []);
  try {
    const sessionFile = await fakePi.sessionFile();
    await fakePi.playTurn("no file");

    expect(existsSync(String(sessionFile))).toBe(false);
    expect(await readdir(cwd)).toEqual([]);
  } finally {
    await fakePi.stop();
  }
});

test("after the server stops, no server or fake Pi process is left", async () => {
  wire.close();
  await engine.close();
  await server.stop();
  expect(isProcessAlive(-server.pid)).toBe(false);
  expect(await processesRunningFrom(fakePiDirectory)).toEqual([]);
});

/** PIDs whose command line names `directory`. */
async function processesRunningFrom(directory: string): Promise<string[]> {
  const { stdout } = await execFileAsync("pgrep", ["-f", directory]).catch((error: { code?: number }) => {
    if (error.code === PGREP_NO_MATCH_EXIT_CODE) return { stdout: "" };
    throw error;
  });
  return stdout.split("\n").filter((line) => line.length > 0);
}
