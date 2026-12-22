// Checkpoints of the Pi service, on the fake Pi's native mode with throwaway agent and state dirs: one per ended turn
// of the active branch, oldest first, none for the running turn; a checkpoint id resolves to its turn's last entry, and
// a malformed id, another session's id and a turn off the active branch resolve `not_found`. No process is left.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { appendFile, mkdir, mkdtemp, readdir, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import type {
  AgentDefinition,
  Checkpoint,
  CheckpointId,
  Engine,
  HarnessId,
  ModelId,
  SessionId,
  TurnId,
} from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { connectService, stopService, type ServiceClient } from "../../src/pi/client";
import { encodeCheckpointId, decodeTurnId } from "../../src/pi/ids";
import { CHECKPOINT_METHODS, cutOfCheckpoint } from "../../src/pi/service/checkpoints";
import { activeBranch, parseSessionFile, type PiEntry } from "../../src/pi/sessionFile";
import { TURN_MARKER_TYPE } from "../../src/pi/transcriptItems";
import { busyUntilAborted, FAKE_PI_MODEL, fakePiNativeCommand, fakePiPrompt, reply } from "../support/fakePi";

const execFileAsync = promisify(execFile);
const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const ENDED_TURN_COUNT = 3;
const TEST_TIMEOUT_MS = 30_000;

let root: string;
let agentDir: string;
let stateDir: string;
let engine: Engine;
let service: ServiceClient;
let session: SessionId;
let endedTurns: TurnId[];

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-checkpoints-"));
  agentDir = join(root, "agent");
  stateDir = join(root, "state");
  const workspace = join(root, "workspace");
  await Promise.all([mkdir(agentDir), mkdir(workspace)]);
  engine = await connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
  service = await connectService({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
  session = (await engine.createSession({ agent: AGENT, harness: PI_BARE, model: MODEL, workspace })).id;
  endedTurns = [];
  for (let turn = 1; turn <= ENDED_TURN_COUNT; turn++) endedTurns.push(await runTurn(reply(`answer ${turn}`)));
});

afterAll(async () => {
  await service.close();
  await engine.close();
  await stopService(stateDir);
  await rm(root, { recursive: true, force: true });
});

test("one checkpoint per ended turn, oldest first, none for the running turn", async () => {
  const listed = await listCheckpoints();
  expect(listed.map((checkpoint) => checkpoint.turn)).toEqual(endedTurns);
  expect(listed.map((checkpoint) => checkpoint.id)).toEqual(endedTurns.map(checkpointIdOf));
  expectTimesNonDecreasing(listed);

  const runningTurn = await engine.send(session, { message: [{ type: "text", text: fakePiPrompt(busyUntilAborted()) }] });
  const whileRunning = await listCheckpoints();
  await engine.interrupt(session);
  await engine.awaitTurn(runningTurn);
  const afterInterrupt = await listCheckpoints();

  expect(whileRunning).toEqual(listed);
  expect(afterInterrupt.map((checkpoint) => checkpoint.turn)).toEqual([...endedTurns, runningTurn]);
  expectTimesNonDecreasing(afterInterrupt);
  endedTurns.push(runningTurn);
}, TEST_TIMEOUT_MS);

test("a checkpoint cuts its conversation at its turn's last entry", async () => {
  const branch = await readActiveBranch();
  const [firstTurn, secondTurn] = endedTurns;

  const cut = cutOfCheckpoint(session, branch, checkpointIdOf(firstTurn!));

  const secondTurnStart = branch.findIndex((entry) => isMarkerOf(entry, secondTurn!));
  expect(cut.conversation).toEqual(branch.slice(0, secondTurnStart));
  expect(cut.checkpoint).toEqual({ id: checkpointIdOf(firstTurn!), turn: firstTurn!, at: branch[secondTurnStart - 1]!.timestamp });
});

test("a malformed id, another session's id and a turn off the active branch resolve not_found", async () => {
  const [firstTurn, secondTurn] = endedTurns;
  const otherSession = crypto.randomUUID() as SessionId;
  const firstTurnKey = decodeTurnId(firstTurn!).key;
  const branchBeforeMove = await readActiveBranch();
  const firstTurnEnd = cutOfCheckpoint(session, branchBeforeMove, checkpointIdOf(firstTurn!)).conversation.at(-1)!;

  await moveLeafTo(firstTurnEnd);
  const branch = await readActiveBranch();
  const resolving = (checkpoint: CheckpointId) => () => cutOfCheckpoint(session, branch, checkpoint);

  for (const checkpoint of [
    "not json" as CheckpointId,
    JSON.stringify([session, firstTurnKey]) as CheckpointId,
    encodeCheckpointId(otherSession, firstTurnKey),
    checkpointIdOf(secondTurn!),
  ]) {
    expect(resolving(checkpoint)).toThrow(expect.objectContaining({ code: "not_found" }));
  }
  expect((await listCheckpoints()).map((checkpoint) => checkpoint.turn)).toEqual([firstTurn]);
});

test("after stopService no process of the test is left", async () => {
  await service.close();
  await stopService(stateDir);
  expect(await processesUnder(root)).toEqual([]);
});

async function runTurn(prompt: string): Promise<TurnId> {
  const turn = await engine.send(session, { message: [{ type: "text", text: fakePiPrompt(prompt) }] });
  expect((await engine.awaitTurn(turn)).status).toBe("completed");
  return turn;
}

function listCheckpoints(): Promise<Checkpoint[]> {
  return service.call<Checkpoint[]>(CHECKPOINT_METHODS.checkpoints, { id: session });
}

function checkpointIdOf(turn: TurnId): CheckpointId {
  return encodeCheckpointId(session, decodeTurnId(turn).key);
}

function expectTimesNonDecreasing(checkpoints: readonly Checkpoint[]): void {
  const times = checkpoints.map((checkpoint) => Date.parse(checkpoint.at));
  expect(times.every((time) => Number.isFinite(time))).toBe(true);
  expect(times).toEqual(times.toSorted((left, right) => left - right));
}

function isMarkerOf(entry: PiEntry, turn: TurnId): boolean {
  const isMarker = entry.type === "custom" && entry.customType === TURN_MARKER_TYPE;
  return isMarker && (entry.data as { turn?: string } | undefined)?.turn === decodeTurnId(turn).key;
}

async function sessionFile(): Promise<string> {
  const sessionsDirectory = join(agentDir, "sessions");
  const files = await readdir(sessionsDirectory, { recursive: true });
  const file = files.find((name) => name.endsWith(`_${session}.jsonl`));
  if (file === undefined) throw new Error(`No session file of ${session} below ${sessionsDirectory}`);
  return join(sessionsDirectory, file);
}

async function readActiveBranch(): Promise<PiEntry[]> {
  return activeBranch(parseSessionFile(await readFile(await sessionFile())).entries);
}

/** Moves the session's leaf to `target` as a rewind records it: one `custom` entry whose parent is `target`. */
async function moveLeafTo(target: PiEntry): Promise<void> {
  const record = {
    type: "custom",
    id: crypto.randomUUID().slice(0, 8),
    parentId: target.id,
    timestamp: new Date().toISOString(),
    customType: "checkpoints-test.leaf-move",
  };
  await appendFile(await sessionFile(), `${JSON.stringify(record)}\n`);
}

async function processesUnder(directory: string): Promise<string[]> {
  const { stdout } = await execFileAsync("pgrep", ["-f", directory]).catch((error: { code?: number }) => {
    if (error.code === 1) return { stdout: "" };
    throw error;
  });
  return stdout.split("\n").filter((line) => line !== "");
}
