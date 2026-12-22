// Fork of the Pi engine, on the fake Pi's native mode with throwaway agent and state dirs: a fork holds the source's
// active branch up to a turn's end in a file of the shape Pi's own fork writes, runs its own turns with the source's
// setup, and leaves the source's file untouched; a running turn is never part of a fork. No process is left.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, readdir, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import type {
  AgentDefinition,
  CheckpointId,
  Engine,
  HarnessId,
  ModelId,
  SessionId,
  SessionSummary,
  TurnId,
} from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { stopService } from "../../src/pi/client";
import { decodeTurnId, encodeCheckpointId } from "../../src/pi/ids";
import { activeBranch, parseSessionFile } from "../../src/pi/sessionFile";
import {
  busyUntilAborted,
  FAKE_PI_MODEL,
  fakePiNativeCommand,
  fakePiPrompt,
  loadedDefinition,
  reply,
  revealConversation,
} from "../support/fakePi";

const execFileAsync = promisify(execFile);
const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const SYSTEM_PROMPT_MARKER = `fork-test-system-prompt-${crypto.randomUUID().slice(0, 8)}`;
const AGENT: AgentDefinition = { systemPrompt: SYSTEM_PROMPT_MARKER, tools: [], mcpServers: [], skills: [], contextFiles: [] };
const ANSWERS = ["answer one", "answer two"];
const TEST_TIMEOUT_MS = 30_000;
/** A process the service takes for a terminal Pi: its program is named `pi`. */
const OUTSIDE_PI_PROGRAM = "pi";
const STAND_IN_CODE = "setInterval(() => {}, 1000)";
const PROCESS_POLL_INTERVAL_MS = 20;
const PROCESS_POLL_LIMIT = 250;

let root: string;
let agentDir: string;
let stateDir: string;
let workspace: string;
let engine: Engine;
let source: SessionId;
let sourceTurns: TurnId[];

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-fork-"));
  agentDir = join(root, "agent");
  stateDir = join(root, "state");
  workspace = join(root, "workspace");
  await Promise.all([mkdir(agentDir), mkdir(workspace)]);
  engine = await connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
  source = (await engine.createSession({ agent: AGENT, harness: PI_BARE, model: MODEL, workspace })).id;
  sourceTurns = [];
  for (const answer of ANSWERS) sourceTurns.push(await runTurn(source, reply(answer)));
});

afterAll(async () => {
  await engine.close();
  await stopService(stateDir);
  await rm(root, { recursive: true, force: true });
});

test("a fork holds the source's ended turns up to its cut, as a session of its own", async () => {
  const [firstTurn] = sourceTurns;
  const fromLatest = await engine.fork(source);
  const fromFirstCheckpoint = await engine.fork(source, checkpointAfter(firstTurn!));

  for (const forked of [fromLatest, fromFirstCheckpoint]) expectForkOfSource(forked);
  expect(new Set([fromLatest.id, fromFirstCheckpoint.id]).size).toBe(2);
  expect(await turnKeysOf(fromLatest.id)).toEqual(sourceTurns.map(turnKeyOf));
  expect(await turnKeysOf(fromFirstCheckpoint.id)).toEqual([turnKeyOf(firstTurn!)]);
  expect(await engine.getSession(fromLatest.id)).toEqual(fromLatest);
  expect((await engine.list()).items.map((summary) => summary.id)).toContain(fromFirstCheckpoint.id);
}, TEST_TIMEOUT_MS);

test("a turn on the fork sees the forked conversation, runs with the source's setup and leaves the source's file as it was", async () => {
  const sourceFile = await sessionFileOf(source);
  const sourceBefore = await readFile(sourceFile);
  const forked = await engine.fork(source, checkpointAfter(sourceTurns[0]!));

  const conversation = await assistantTextOf(forked.id, await runTurn(forked.id, revealConversation()));
  const instructions = await assistantTextOf(forked.id, await runTurn(forked.id, loadedDefinition()));

  expect(JSON.parse(conversation)).toContain(ANSWERS[0]);
  expect(JSON.parse(conversation)).not.toContain(ANSWERS[1]);
  expect((JSON.parse(instructions) as { instructions: string }).instructions).toContain(SYSTEM_PROMPT_MARKER);
  expect(Buffer.compare(await readFile(sourceFile), sourceBefore)).toBe(0);
}, TEST_TIMEOUT_MS);

test("the fork's file starts with a header naming the source's file and holds the source's entries unchanged", async () => {
  const sourceFile = await sessionFileOf(source);
  const forked = await engine.fork(source);

  const forkFile = await sessionFileOf(forked.id);
  const { header, entries } = parseSessionFile(await readFile(forkFile));
  const sourceBranch = activeBranch(parseSessionFile(await readFile(sourceFile)).entries);

  expect(forkFile.startsWith(sourceFile.slice(0, sourceFile.lastIndexOf("/") + 1))).toBe(true);
  expect(header).toMatchObject({ type: "session", version: 3, id: forked.id, cwd: workspace, parentSession: sourceFile });
  expect(entries).toEqual(sourceBranch);
}, TEST_TIMEOUT_MS);

test("a fork while the source runs a turn holds no part of that turn", async () => {
  const runningTurn = await engine.send(source, { message: [{ type: "text", text: fakePiPrompt(busyUntilAborted()) }] });
  const sourceText = await readFile(await sessionFileOf(source), "utf8");
  const forked = await engine.fork(source).finally(() => engine.interrupt(source));
  await engine.awaitTurn(runningTurn);

  const forkText = await readFile(await sessionFileOf(forked.id), "utf8");
  expect(sourceText).toContain(turnKeyOf(runningTurn));
  expect(forkText).not.toContain(turnKeyOf(runningTurn));
  expect(await turnKeysOf(forked.id)).toEqual(sourceTurns.map(turnKeyOf));
}, TEST_TIMEOUT_MS);

test("a source held by a Pi outside the service rejects conflict open_elsewhere", async () => {
  const outsidePi = Bun.spawn([process.execPath, "-e", STAND_IN_CODE, "--session-id", source], {
    argv0: OUTSIDE_PI_PROGRAM,
    stdio: ["ignore", "ignore", "ignore"],
  });
  try {
    await waitFor(async () => (await commandLineOf(outsidePi.pid)).includes(source), "the outside Pi runs");
    await expect(engine.fork(source)).rejects.toMatchObject({ code: "conflict", conflict: "open_elsewhere" });
  } finally {
    outsidePi.kill();
    await outsidePi.exited;
  }
  expect((await engine.fork(source)).parent).toBe(source);
}, TEST_TIMEOUT_MS);

test("an unknown session or checkpoint rejects not_found", async () => {
  const unknownSession = crypto.randomUUID() as SessionId;
  const unknownCheckpoint = encodeCheckpointId(source, crypto.randomUUID());

  for (const forking of [engine.fork(unknownSession), engine.fork(source, unknownCheckpoint)]) {
    await expect(forking).rejects.toMatchObject({ code: "not_found" });
  }
});

test("after stopService no process of the test is left", async () => {
  await engine.close();
  await stopService(stateDir);
  expect(await processesUnder(root)).toEqual([]);
});

async function runTurn(session: SessionId, prompt: string): Promise<TurnId> {
  const turn = await engine.send(session, { message: [{ type: "text", text: fakePiPrompt(prompt) }] });
  expect((await engine.awaitTurn(turn)).status).toBe("completed");
  return turn;
}

function expectForkOfSource(forked: SessionSummary): void {
  expect(forked).toMatchObject({ parent: source, harness: PI_BARE, model: MODEL, workspace, status: "idle" });
  expect(forked.id).not.toBe(source);
}

function turnKeyOf(turn: TurnId): string {
  return decodeTurnId(turn).key;
}

function checkpointAfter(turn: TurnId): CheckpointId {
  return encodeCheckpointId(source, turnKeyOf(turn));
}

/** The keys of the session's turns as its transcript shows them, oldest first. */
async function turnKeysOf(session: SessionId): Promise<string[]> {
  const { items } = await engine.transcript(session);
  return [...new Set(items.map((item) => turnKeyOf(item.turn)))];
}

async function assistantTextOf(session: SessionId, turn: TurnId): Promise<string> {
  const { items } = await engine.transcript(session);
  const [text] = items.flatMap((item) => (item.turn === turn && item.type === "assistant" ? [item.text] : []));
  return text!;
}

async function sessionFileOf(session: SessionId): Promise<string> {
  const sessionsDirectory = join(agentDir, "sessions");
  const files = await readdir(sessionsDirectory, { recursive: true });
  const file = files.find((name) => name.endsWith(`_${session}.jsonl`));
  if (file === undefined) throw new Error(`No session file of ${session} below ${sessionsDirectory}`);
  return join(sessionsDirectory, file);
}

async function commandLineOf(pid: number): Promise<string> {
  return readFile(`/proc/${pid}/cmdline`, "utf8").catch(() => "");
}

async function waitFor(condition: () => Promise<boolean>, what: string): Promise<void> {
  for (let attempt = 0; attempt < PROCESS_POLL_LIMIT; attempt++) {
    if (await condition()) return;
    await Bun.sleep(PROCESS_POLL_INTERVAL_MS);
  }
  throw new Error(`Timed out waiting until ${what}`);
}

async function processesUnder(directory: string): Promise<string[]> {
  const { stdout } = await execFileAsync("pgrep", ["-f", directory]).catch((error: { code?: number }) => {
    if (error.code === 1) return { stdout: "" };
    throw error;
  });
  return stdout.split("\n").filter((line) => line !== "");
}
