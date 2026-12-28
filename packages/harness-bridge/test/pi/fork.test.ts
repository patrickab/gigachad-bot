import { afterAll, beforeAll, expect, test } from "bun:test";
import { mkdir, mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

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

import { stopService } from "../../src/pi/client";
import { decodeTurnId, encodeCheckpointId } from "../../src/pi/ids";
import { activeBranch, parseSessionFile } from "../../src/pi/sessionFile";
import {
  busyUntilAborted,
  FAKE_PI_MODEL,
  fakePiPrompt,
  loadedDefinition,
  reply,
  revealConversation,
} from "../support/fakePi";
import { connectQuietPi, showProcess } from "../support/quietService";
import { findSessionFile, waitFor } from "../support/piSessions";

const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const SYSTEM_PROMPT_MARKER = `fork-test-system-prompt-${crypto.randomUUID().slice(0, 8)}`;
const AGENT: AgentDefinition = { systemPrompt: SYSTEM_PROMPT_MARKER, tools: [], mcpServers: [], skills: [], contextFiles: [] };
const ANSWERS = ["answer one", "answer two"];
const TEST_TIMEOUT_MS = 30_000;
// The service takes a program named `pi` for a terminal Pi.
const OUTSIDE_PI_PROGRAM = "pi";
const STAND_IN_CODE = "setInterval(() => {}, 1000)";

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
  engine = await connectQuietPi({ agentDir, stateDir });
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
    await showProcess(stateDir, outsidePi.pid);
    await expect(engine.fork(source)).rejects.toMatchObject({ code: "conflict", conflict: "open_elsewhere" });
  } finally {
    outsidePi.kill();
    await outsidePi.exited;
  }
  expect((await engine.fork(source)).parent).toBe(source);
}, TEST_TIMEOUT_MS);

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

async function turnKeysOf(session: SessionId): Promise<string[]> {
  const { items } = await engine.transcript(session);
  return [...new Set(items.map((item) => turnKeyOf(item.turn)))];
}

async function assistantTextOf(session: SessionId, turn: TurnId): Promise<string> {
  const { items } = await engine.transcript(session);
  const [text] = items.flatMap((item) => (item.turn === turn && item.type === "assistant" ? [item.text] : []));
  return text!;
}

const sessionFileOf = (session: SessionId) => findSessionFile(agentDir, session);

async function commandLineOf(pid: number): Promise<string> {
  return readFile(`/proc/${pid}/cmdline`, "utf8").catch(() => "");
}

