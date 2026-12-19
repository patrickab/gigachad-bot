// The fake Codex app-server's scenario builders on the fork's real server: each makes the `codex-bare` turn its
// description states, as the fork stores it, and nothing is left running afterwards.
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
  fail,
  FAKE_CODEX_MODEL,
  FAKE_CODEX_REPLY_PREFIX,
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
