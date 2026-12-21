// The fake Pi CLI's scripted turns on the fork's real server: each directive reaches the fork's stored thread
// as the real Pi's records would, and a prompt without directives still gets the echo reply.
// Its session file, extension dialogs and output (status, notice, widget, custom messages) and command list are
// checked on the fake alone, spoken to over its RPC stdin
// and stdout without the server. Turn usage values are not asserted here: the conformance suite owns them.
// The MCP client steps run the fake standalone (no fork) against a stub of contract `tool-server`'s `POST /mcp`.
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
  appendNativePiExchange,
  askDialog,
  busyUntilAborted,
  callServerTool,
  failingTurn,
  FAKE_BASE_CONTEXT_TOKENS,
  FAKE_CONTEXT_TOKENS_PER_TURN,
  FAKE_PI_COMMANDS,
  FAKE_PI_MODEL,
  FAKE_PI_REPLY_PREFIX,
  fakePiPrompt,
  type FakePiDialog,
  foldContext,
  listServerTools,
  loadedDefinition,
  notify,
  pruneToolCalls,
  reasoning,
  reply,
  reportContextUsage,
  revealConversation,
  revealPrompt,
  revealSteer,
  sendCustomMessage,
  setStatusLine,
  setWidget,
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

  expect((await engine.awaitTurn(turn)).status).toBe("completed");
  const items = await storedItemsOf(turn);
  expect(items.map(({ type, status, text }) => ({ type, status, text }))).toEqual([
    { type: "assistant_message", status: "completed", text: `${FAKE_PI_REPLY_PREFIX}${prompt}` },
  ]);
}, TURN_TIMEOUT_MS);

test("streamed text keeps the turn running between deltas and is stored as the whole text", async () => {
  const chunks = ["one ", "two ", "three"];
  const { session, turn } = await startTurn(streamedText(chunks, { pauseMs: 400 }));

  expect((await engine.getSession(session)).status).toBe("running");
  expect((await engine.awaitTurn(turn)).status).toBe("completed");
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

  expect((await engine.awaitTurn(turn)).status).toBe("completed");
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

  expect((await engine.awaitTurn(turn)).status).toBe("completed");
  expect((await engine.awaitTurn(emptyTurn)).status).toBe("completed");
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

  expect((await engine.awaitTurn(turn)).status).toBe("completed");
  expect(await assistantTextsOf(turn)).toEqual([expect.stringContaining("prompt-marker")]);
}, TURN_TIMEOUT_MS);

test("revealSteer keeps running until a steer arrives, then completes with the steer it received", async () => {
  const { session, turn } = await startTurn(revealSteer());

  await engine.send(session, { message: [{ type: "text", text: "steer-marker" }], delivery: "steer" });

  expect((await engine.awaitTurn(turn)).status).toBe("completed");
  expect(await assistantTextsOf(turn)).toEqual([expect.stringContaining("steer-marker")]);
}, TURN_TIMEOUT_MS);

test("a steer into a busy turn is answered as queued, read as a user message at the marker and dropped by clear_queue", async () => {
  const fakePi = new FakePiProcess(await mkdtemp(join(root, "steer-cwd-")), []);
  const isUserMessageStart = (record: PiRecord) =>
    record.type === "message_start" && (record.message as { role?: string }).role === "user";
  try {
    await fakePi.request({ type: "prompt", message: revealSteer({ unreadMs: 300 }) });
    const answered = await fakePi.request({ type: "prompt", message: "read me", streamingBehavior: "steer" });
    expect(answered).toMatchObject({ success: true, data: { disposition: "queued" } });
    expect(fakePi.buffered().filter(isUserMessageStart)).toEqual([]);

    const read = await fakePi.next(isUserMessageStart);
    expect(read.message).toMatchObject({ role: "user", content: [{ type: "text", text: "read me" }] });
    await fakePi.next((record) => record.type === "agent_settled");
    fakePi.takeBuffered();

    await fakePi.request({ type: "prompt", message: busyUntilAborted() });
    await fakePi.request({ type: "prompt", message: "drop me", streamingBehavior: "steer" });
    const cleared = await fakePi.request({ type: "clear_queue" });
    expect(cleared).toMatchObject({ success: true, data: { steering: ["drop me"], followUp: [] } });
    await fakePi.request({ type: "abort" });
    await fakePi.next((record) => record.type === "agent_settled");
    expect(fakePi.buffered().filter(isUserMessageStart)).toEqual([]);
  } finally {
    await fakePi.stop();
  }
});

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

  /** Writes `record` as is: for records Pi answers with no `response`. */
  send(record: PiRecord): void {
    this.process.stdin.write(`${JSON.stringify(record)}\n`);
  }

  /** The records received and not yet taken. */
  buffered(): PiRecord[] {
    return [...this.records];
  }

  /** Takes every record received so far. */
  takeBuffered(): PiRecord[] {
    return this.records.splice(0);
  }

  /** Closes stdin as the fork does when done; resolves the exit code. */
  async stop(): Promise<number> {
    this.process.stdin.end();
    return this.process.exited;
  }

  /** The first record so far, or still to come, that `matches`; taken out of the buffer. */
  async next(matches: (record: PiRecord) => boolean): Promise<PiRecord> {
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

test("the exchange appender chains a user and an assistant message to the file's last entry and keeps its bytes", async () => {
  const sessionFile = await writeNativePiSession(root, await mkdtemp(join(root, "session-cwd-")));
  const bytesBefore = await readFile(sessionFile, "utf8");

  await appendNativePiExchange(sessionFile, { user: "outside question", assistant: "outside answer" });

  const content = await readFile(sessionFile, "utf8");
  expect(content.startsWith(bytesBefore)).toBe(true);
  expect(content.endsWith("\n")).toBe(true);
  type Entry = { id: string; parentId: string | null };
  const entries = content.trimEnd().split("\n").map((line) => JSON.parse(line) as Entry);
  const [lastBefore, user, assistant] = entries.slice(-3);
  expect(user!.parentId).toBe(lastBefore!.id);
  expect(assistant!.parentId).toBe(user!.id);
  expect((await messagesIn(sessionFile)).slice(-2)).toEqual([
    { role: "user", text: "outside question" },
    { role: "assistant", text: "outside answer" },
  ]);
});

test("revealConversation answers the attached file's messages and the played exchanges, never a later append", async () => {
  const cwd = await mkdtemp(join(root, "session-cwd-"));
  const sessionFile = await writeNativePiSession(root, cwd);
  await appendNativePiExchange(sessionFile, { user: "before start", assistant: "seen at start" });
  const fakePi = new FakePiProcess(cwd, ["--session", sessionFile]);
  const revealedConversation = async () => {
    await fakePi.playTurn(revealConversation());
    const answer = fakePi.takeBuffered().filter((record) => record.type === "message_end").at(-1)!;
    return JSON.parse((answer.message as { content: { text: string }[] }).content[0]!.text) as string[];
  };
  const loaded = ["What is in this workspace?", "Nothing yet.", "before start", "seen at start"];
  try {
    expect(await revealedConversation()).toEqual(loaded);

    await fakePi.playTurn("played");
    await appendNativePiExchange(sessionFile, { user: "behind the process", assistant: "unseen" });

    expect(await revealedConversation()).toEqual([
      ...loaded,
      revealConversation(),
      JSON.stringify(loaded),
      "played",
      `${FAKE_PI_REPLY_PREFIX}played`,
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

type DialogCase = {
  dialog: FakePiDialog;
  /** The `extension_ui_request` fields besides `type` and `id`. */
  expectedRequest: PiRecord;
  /** What the fork sends back besides `type` and `id`. */
  response: PiRecord;
  expectedAnswer: string;
};

const DIALOG_CASES: DialogCase[] = [
  {
    dialog: { kind: "select", title: "Pick", options: ["main", "dev"] },
    expectedRequest: { method: "select", title: "Pick", options: ["main", "dev"] },
    response: { value: "dev" },
    expectedAnswer: "dev",
  },
  {
    dialog: { kind: "confirm", title: "Delete?", message: "Removes files." },
    expectedRequest: { method: "confirm", title: "Delete?", message: "Removes files." },
    response: { confirmed: false },
    expectedAnswer: "false",
  },
  {
    dialog: { kind: "input", title: "Branch", multiline: false },
    expectedRequest: { method: "input", title: "Branch" },
    response: { value: "feature/x" },
    expectedAnswer: "feature/x",
  },
  {
    dialog: { kind: "input", title: "Message", multiline: true, prefill: "Draft" },
    expectedRequest: { method: "editor", title: "Message", prefill: "Draft" },
    response: { cancelled: true },
    expectedAnswer: "cancelled",
  },
];

test.each(DIALOG_CASES)("the fake asks a $dialog.kind dialog and completes with the answer it is sent", async (dialogCase) => {
  const fakePi = new FakePiProcess(await mkdtemp(join(root, "dialog-cwd-")), []);
  try {
    await fakePi.request({ type: "prompt", message: askDialog(dialogCase.dialog) });
    const request = await fakePi.next((record) => record.type === "extension_ui_request");
    expect(request).toEqual({ type: "extension_ui_request", id: expect.any(String), ...dialogCase.expectedRequest });

    fakePi.send({ type: "extension_ui_response", id: request.id, ...dialogCase.response });
    const answer = await fakePi.next((record) => record.type === "message_end");
    await fakePi.next((record) => record.type === "agent_settled");

    expect(answer.message).toMatchObject({ content: [{ type: "text", text: dialogCase.expectedAnswer }] });
    expect(fakePi.buffered().filter((record) => record.type === "response")).toEqual([]);
  } finally {
    await fakePi.stop();
  }
});

test("the fake lists its commands, handles the turnless one without agent records and exits 0 on stdin's end", async () => {
  const fakePi = new FakePiProcess(await mkdtemp(join(root, "commands-cwd-")), ["--no-session"]);
  const listed = await fakePi.request({ type: "get_commands" });
  const handled = await fakePi.request({ type: "prompt", message: `/${FAKE_PI_COMMANDS.turnless} now` });
  await fakePi.request({ type: "get_state" });
  const recordsAfterCommand = fakePi.buffered();

  expect(listed).toMatchObject({
    success: true,
    data: {
      commands: [
        { name: FAKE_PI_COMMANDS.turnStarting, source: "prompt" },
        { name: FAKE_PI_COMMANDS.turnless, source: "extension" },
      ],
    },
  });
  expect(handled).toMatchObject({ success: true, data: { disposition: "handled" } });
  expect(recordsAfterCommand).toEqual([]);
  expect(await fakePi.stop()).toBe(0);
});

type ExtensionOutputCase = {
  name: string;
  directive: string;
  /** The fake's records of the step, without the turn's own (`agent_*`, assistant messages). */
  expectedRecords: PiRecord[];
};

const EXTENSION_OUTPUT_CASES: ExtensionOutputCase[] = [
  {
    name: "a status set",
    directive: setStatusLine("build", "3 running"),
    expectedRecords: [
      { type: "extension_ui_request", id: expect.any(String), method: "setStatus", statusKey: "build", statusText: "3 running" },
    ],
  },
  {
    name: "a status cleared",
    directive: setStatusLine("build", null),
    expectedRecords: [{ type: "extension_ui_request", id: expect.any(String), method: "setStatus", statusKey: "build" }],
  },
  {
    name: "a notice",
    directive: notify("warning", "disk almost full"),
    expectedRecords: [
      { type: "extension_ui_request", id: expect.any(String), method: "notify", message: "disk almost full", notifyType: "warning" },
    ],
  },
  {
    name: "a widget",
    directive: setWidget("progress", ["step 1", "step 2"], "belowEditor"),
    expectedRecords: [
      {
        type: "extension_ui_request",
        id: expect.any(String),
        method: "setWidget",
        widgetKey: "progress",
        widgetLines: ["step 1", "step 2"],
        widgetPlacement: "belowEditor",
      },
    ],
  },
  {
    name: "a custom message",
    directive: sendCustomMessage("memo", "remember this", { display: true, details: { tag: 7 } }),
    expectedRecords: ["message_start", "message_end"].map((type) => ({
      type,
      message: { role: "custom", customType: "memo", content: "remember this", display: true, details: { tag: 7 }, timestamp: expect.any(Number) },
    })),
  },
];

/** The records of `fakePi`'s next turn up to its settle, without the turn's own records. */
async function extensionOutputOfTurn(fakePi: FakePiProcess, prompt: string): Promise<PiRecord[]> {
  await fakePi.playTurn(prompt);
  const isTurnOwnRecord = (record: PiRecord) =>
    String(record.type).startsWith("agent_") ||
    record.type === "response" ||
    (record.message as { role?: string } | undefined)?.role === "assistant" ||
    record.type === "message_update";
  return fakePi.takeBuffered().filter((record) => !isTurnOwnRecord(record));
}

test.each(EXTENSION_OUTPUT_CASES)("the fake plays $name as the Pi RPC records a real Pi sends", async (outputCase) => {
  const fakePi = new FakePiProcess(await mkdtemp(join(root, "extension-cwd-")), []);
  try {
    expect(await extensionOutputOfTurn(fakePi, outputCase.directive)).toEqual(outputCase.expectedRecords);
  } finally {
    await fakePi.stop();
  }
});

test("the fake reports a context usage as the context-usage extension's widget line, parts at 4 chars per token", async () => {
  const fakePi = new FakePiProcess(await mkdtemp(join(root, "extension-cwd-")), []);
  try {
    const report = {
      systemPrompt: 31,
      contextFiles: [{ path: "/w/AGENTS.md", tokens: 12 }],
      builtinTools: 20,
      mcpServers: [{ name: "kit", tokens: 9 }],
    };
    const [widget] = await extensionOutputOfTurn(fakePi, reportContextUsage(report));

    expect(widget).toMatchObject({ method: "setWidget", widgetKey: "context_usage" });
    const event = JSON.parse((widget!.widgetLines as string[])[0]!);
    expect(event).toMatchObject({ type: "context_usage", version: 1, breakdown: { tokens: 72, estimated: false } });
    type Category = { id: string; tokens: number; items?: { name: string; chars: number }[] };
    const promptCategories = (event.breakdown.categories as Category[]).filter((category) => category.items);
    expect(promptCategories.map(({ id, tokens, items }) => ({ id, tokens, items }))).toEqual([
      { id: "system", tokens: 16, items: [{ name: "(untagged)", chars: 64 }] },
      { id: "contextFiles", tokens: 12, items: [{ name: "/w/AGENTS.md", chars: 48 }] },
      { id: "skills", tokens: 15, items: [{ name: "fake-skill", chars: 60 }] },
      { id: "tools", tokens: 29, items: [{ name: "read", chars: 80 }, { name: "mcp__kit__tool", chars: 36 }] },
    ]);
  } finally {
    await fakePi.stop();
  }
});

test("the fake folds the turns it played and prunes the tool calls of its turn as pi-context-prune's messages", async () => {
  const fakePi = new FakePiProcess(await mkdtemp(join(root, "extension-cwd-")), []);
  try {
    await extensionOutputOfTurn(fakePi, "first");

    const fold = await extensionOutputOfTurn(fakePi, foldContext({ summary: "both turns", fromTurn: 1, toTurn: 2 }));
    expect(fold.at(-1)).toMatchObject({
      type: "message_end",
      message: {
        role: "custom",
        customType: "context-fold",
        display: false,
        details: { folds: [{ summary: "both turns", fromTurn: 1, toTurn: 2, fromTs: expect.any(Number), toTs: expect.any(Number) }] },
      },
    });

    const prompt = fakePiPrompt(
      toolCall({ name: "lookup", input: {}, output: "a" }),
      toolCall({ name: "lookup", input: {}, output: "b" }),
      pruneToolCalls("two lookups"),
    );
    const pruned = await extensionOutputOfTurn(fakePi, prompt);
    const toolCallIds = pruned.filter((record) => record.type === "tool_execution_start").map((record) => record.toolCallId);
    expect(toolCallIds).toHaveLength(2);
    expect(pruned.at(-1)).toMatchObject({
      type: "message_end",
      message: {
        role: "custom",
        customType: "context-prune-summary",
        content: "two lookups",
        details: { toolCallRefs: toolCallIds.map((toolCallId) => ({ toolCallId, shortId: expect.any(String) })) },
      },
    });
  } finally {
    await fakePi.stop();
  }
});

test("the fake reports the per-tool, skill, conversation and compaction reserve detail a context usage names", async () => {
  const fakePi = new FakePiProcess(await mkdtemp(join(root, "extension-cwd-")), []);
  try {
    const report = {
      systemPrompt: 30,
      contextFiles: [],
      builtinTools: 20,
      builtinToolRows: [{ name: "read", tokens: 12 }, { name: "bash", tokens: 8 }],
      mcpServers: [{ name: "kit", tokens: 9, tools: [{ name: "search", tokens: 5 }, { name: "fetch", tokens: 4 }] }],
      skills: [{ name: "review", tokens: 10 }, { name: "deploy", tokens: 6 }],
      conversation: { user: 3, assistant: 5, thinking: 2, toolCalls: 4, toolResults: 7, other: 1 },
      compactionReserveTokens: 16_384,
    };
    const [widget] = await extensionOutputOfTurn(fakePi, reportContextUsage(report));

    const { breakdown } = JSON.parse((widget!.widgetLines as string[])[0]!);
    type Category = { id: string; group: string; tokens: number; items?: { name: string; chars: number }[] };
    const categories = breakdown.categories as Category[];
    expect(categories.map(({ id, tokens, items }) => ({ id, tokens, items }))).toEqual([
      { id: "system", tokens: 14, items: [{ name: "(untagged)", chars: 56 }] },
      { id: "contextFiles", tokens: 0, items: [] },
      { id: "skills", tokens: 16, items: [{ name: "review", chars: 40 }, { name: "deploy", chars: 24 }] },
      {
        id: "tools",
        tokens: 29,
        items: [
          { name: "read", chars: 48 },
          { name: "bash", chars: 32 },
          { name: "mcp__kit__search", chars: 20 },
          { name: "mcp__kit__fetch", chars: 16 },
        ],
      },
      { id: "user", tokens: 3, items: undefined },
      { id: "assistant", tokens: 5, items: undefined },
      { id: "thinking", tokens: 2, items: undefined },
      { id: "toolCalls", tokens: 4, items: undefined },
      { id: "toolResults", tokens: 7, items: undefined },
      { id: "summaries", tokens: 0, items: undefined },
      { id: "other", tokens: 1, items: undefined },
    ]);
    expect(breakdown.compaction).toEqual({ enabled: true, reserveTokens: 16_384 });
  } finally {
    await fakePi.stop();
  }
});

test("the fake's context usage without detail reports empty conversation categories and a zero reserve", async () => {
  const fakePi = new FakePiProcess(await mkdtemp(join(root, "extension-cwd-")), []);
  try {
    const report = { systemPrompt: 4, contextFiles: [], builtinTools: 2, mcpServers: [] };
    const [widget] = await extensionOutputOfTurn(fakePi, reportContextUsage(report));

    const { breakdown } = JSON.parse((widget!.widgetLines as string[])[0]!);
    type Category = { id: string; group: string; tokens: number };
    const conversation = (breakdown.categories as Category[]).filter((category) => category.group === "conversation");
    expect(conversation.map(({ id, tokens }) => ({ id, tokens }))).toEqual(
      ["user", "assistant", "thinking", "toolCalls", "toolResults", "summaries", "other"].map((id) => ({ id, tokens: 0 })),
    );
    expect(breakdown.compaction).toEqual({ enabled: true, reserveTokens: 0 });
  } finally {
    await fakePi.stop();
  }
});

test("a fold carries title, ledger and freed characters, and covers the earlier folds inside its turns as children", async () => {
  const fakePi = new FakePiProcess(await mkdtemp(join(root, "extension-cwd-")), []);
  type FoldRecord = { id: string; ledger: { id: string; text: string }[] } & Record<string, unknown>;
  const foldOfTurn = async (prompt: string): Promise<FoldRecord> => {
    const records = await extensionOutputOfTurn(fakePi, prompt);
    const message = records.at(-1)!.message as { details: { folds: FoldRecord[] } };
    return message.details.folds[0]!;
  };
  try {
    await extensionOutputOfTurn(fakePi, "first");
    await extensionOutputOfTurn(fakePi, "second");

    const plain = await foldOfTurn(foldContext({ summary: "the first turn", fromTurn: 1, toTurn: 1 }));
    expect(plain).toEqual({
      id: expect.any(String),
      kind: "qa",
      title: "the first turn",
      summary: "the first turn",
      ledger: [],
      supersedes: [],
      fromTs: expect.any(Number),
      toTs: expect.any(Number),
      fromTurn: 1,
      toTurn: 1,
      children: [],
    });

    const detailed = await foldOfTurn(
      foldContext({ summary: "the second turn", fromTurn: 2, toTurn: 2, title: "Second", ledger: ["use bun"] }),
    );
    expect(detailed).toMatchObject({ kind: "qa", title: "Second", ledger: [{ id: expect.any(String), text: "use bun" }], children: [] });

    const epoch = await foldOfTurn(
      foldContext({ summary: "so far", fromTurn: 1, toTurn: 4, title: "Epoch", ledger: ["keep tests"], freedTokens: 50 }),
    );
    expect(epoch).toMatchObject({ kind: "epoch", title: "Epoch", children: [plain.id, detailed.id] });
    expect(epoch.ledger).toEqual([detailed.ledger[0]!, { id: expect.any(String), text: "keep tests" }]);
    expect(new Set(epoch.ledger.map((entry) => entry.id)).size).toBe(2);
    expect((epoch.beforeChars as number) - (epoch.afterChars as number)).toBe(200);
  } finally {
    await fakePi.stop();
  }
});

type StubMcpRequest = { authorization: string | null; method: string; params?: { name?: string; arguments?: unknown } };
/** The fields of the fake's output records the standalone test reads. */
type PiOutputRecord = {
  type: string;
  message?: { content: unknown };
  toolName?: string;
  isError?: boolean;
  result?: { content: { text: string }[] };
};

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
      // The SDK's transport may answer as an event stream; covers that form of the answer.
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

/** Runs the fake as its own process with `agentDirectory`, plays `prompt` as one turn and answers its records. */
async function playStandalone(agentDirectory: string, prompt: string): Promise<PiOutputRecord[]> {
  const fakePiPath = join(import.meta.dir, "fakePi.ts");
  const fake = Bun.spawn([process.execPath, fakePiPath, "--mode", "rpc", "--agent-dir", agentDirectory], {
    cwd: agentDirectory,
    stdin: "pipe",
    stdout: "pipe",
  });
  fake.stdin.write(`${JSON.stringify({ id: "1", type: "prompt", message: prompt })}\n`);
  fake.stdin.flush();
  const records: PiOutputRecord[] = [];
  let buffered = "";
  for await (const chunk of fake.stdout.pipeThrough(new TextDecoderStream())) {
    buffered += chunk;
    const lines = buffered.split("\n");
    buffered = lines.pop()!;
    records.push(...lines.map((line) => JSON.parse(line) as PiOutputRecord));
    if (records.some((record) => record.type === "agent_settled")) break;
  }
  fake.stdin.end();
  await fake.exited;
  return records;
}

test("standalone, the fake acts as Pi's MCP client on the HTTP entry of its agent dir's mcp.json", async () => {
  const stub = startStubMcpServer();
  const agentDirectory = await mkdtemp(join(root, "agent-dir-"));
  // The shape the fork's `piMcpConfig` writes for an HTTP server, `$` escaped as `$$`.
  const kitEntry = { url: stub.url, headers: { Authorization: "Bearer to$$ken" }, exposure: "direct" };
  const mcpConfig = { mcpServers: { kit: kitEntry } };
  await writeFile(join(agentDirectory, "mcp.json"), JSON.stringify(mcpConfig));
  try {
    const listed = await playStandalone(agentDirectory, listServerTools("kit"));
    const called = await playStandalone(
      agentDirectory,
      fakePiPrompt(callServerTool("kit", "echo", { word: "hi" }), callServerTool("kit", "broken", {})),
    );

    const finalAssistant = listed.filter((record) => record.type === "message_end").at(-1)!.message!;
    expect(finalAssistant.content).toEqual([{ type: "text", text: JSON.stringify(STUB_TOOL_NAMES) }]);
    const toolEnds = called.filter((record) => record.type === "tool_execution_end");
    const toolOutcomes = toolEnds.map(({ toolName, isError, result }) => ({ toolName, isError, text: result?.content[0]?.text }));
    expect(toolOutcomes).toEqual([
      { toolName: "mcp__kit__echo", isError: false, text: 'echoed {"word":"hi"}' },
      { toolName: "mcp__kit__broken", isError: true, text: "tool broken refused" },
    ]);
    const echoCall = stub.received.find((request) => request.method === "tools/call");
    expect(echoCall).toEqual({
      authorization: "Bearer to$ken",
      method: "tools/call",
      params: { name: "echo", arguments: { word: "hi" } },
    });
    expect(called.at(-1)).toEqual({ type: "agent_settled" });
  } finally {
    stub.stop();
  }
}, TURN_TIMEOUT_MS);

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
