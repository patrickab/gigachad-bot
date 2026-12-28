// The Pi service's checkpoints of a session, one per ended turn: what is listed, where one cuts the conversation and
// which ids resolve.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { appendFile, readFile } from "node:fs/promises";

import type { Checkpoint, CheckpointId, SessionId, TurnId } from "harness-bridge";

import { completeTurn, EMPTY_AGENT, textMessage } from "../../src/conformance/subject";
import { connectService, type ServiceClient } from "../../src/pi/client";
import { encodeCheckpointId, decodeTurnId } from "../../src/pi/ids";
import { conversationUpTo } from "../../src/pi/service/checkpoints";
import { TURN_MARKER_TYPE } from "../../src/pi/piExtension";
import { CHECKPOINT_METHODS } from "../../src/pi/wire/operations";
import { activeBranch, parseSessionFile, type PiEntry } from "../../src/pi/sessionFile";
import { busyUntilAborted, fakePiNativeCommand, fakePiPrompt, reply } from "../support/fakePi";
import { createFakeSession, findSessionFile } from "../support/piSessions";
import { usePi } from "../support/quietService";

const ENDED_TURN_COUNT = 3;
const TEST_TIMEOUT_MS = 30_000;

const home = usePi();
let service: ServiceClient;
let session: SessionId;
let endedTurns: TurnId[];

beforeAll(async () => {
  const { agentDir, stateDir, workspace } = home;
  service = await connectService({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
  session = await createFakeSession(home.engine, { agent: EMPTY_AGENT, workspace });
  endedTurns = [];
  for (let turn = 1; turn <= ENDED_TURN_COUNT; turn++) endedTurns.push(await runTurn(reply(`answer ${turn}`)));
});

afterAll(async () => {
  await service.close();
});

test("one checkpoint per ended turn, oldest first, none for the running turn", async () => {
  const listed = await listCheckpoints();
  expect(listed.map((checkpoint) => checkpoint.turn)).toEqual(endedTurns);
  expect(listed.map((checkpoint) => checkpoint.id)).toEqual(endedTurns.map(checkpointIdOf));
  expectTimesNonDecreasing(listed);

  const runningTurn = await home.engine.send(session, { message: textMessage(fakePiPrompt(busyUntilAborted())) });
  const whileRunning = await listCheckpoints();
  await home.engine.interrupt(session);
  await home.engine.awaitTurn(runningTurn);
  const afterInterrupt = await listCheckpoints();

  expect(whileRunning).toEqual(listed);
  expect(afterInterrupt.map((checkpoint) => checkpoint.turn)).toEqual([...endedTurns, runningTurn]);
  expectTimesNonDecreasing(afterInterrupt);
  endedTurns.push(runningTurn);
}, TEST_TIMEOUT_MS);

test("a checkpoint cuts its conversation at its turn's last entry", async () => {
  const branch = await readActiveBranch();
  const [firstTurn, secondTurn] = endedTurns;

  const conversation = conversationUpTo(session, branch, checkpointIdOf(firstTurn!));

  const secondTurnStart = branch.findIndex((entry) => isMarkerOf(entry, secondTurn!));
  expect(conversation).toEqual(branch.slice(0, secondTurnStart));
  expect((await listCheckpoints())[0]).toEqual({ id: checkpointIdOf(firstTurn!), turn: firstTurn!, at: branch[secondTurnStart - 1]!.timestamp });
});

test("a malformed id, another session's id and a turn off the active branch resolve not_found", async () => {
  const [firstTurn, secondTurn] = endedTurns;
  const otherSession = crypto.randomUUID() as SessionId;
  const firstTurnKey = decodeTurnId(firstTurn!).key;
  const branchBeforeMove = await readActiveBranch();
  const firstTurnEnd = conversationUpTo(session, branchBeforeMove, checkpointIdOf(firstTurn!)).at(-1)!;

  await moveLeafTo(firstTurnEnd);
  const branch = await readActiveBranch();
  const resolving = (checkpoint: CheckpointId) => () => conversationUpTo(session, branch, checkpoint);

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

function runTurn(prompt: string): Promise<TurnId> {
  return completeTurn(home.engine, session, fakePiPrompt(prompt));
}

function listCheckpoints(): Promise<Checkpoint[]> {
  return service.call(CHECKPOINT_METHODS.checkpoints, { id: session });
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

const sessionFile = () => findSessionFile(home.agentDir, session);

async function readActiveBranch(): Promise<PiEntry[]> {
  return activeBranch(parseSessionFile(await readFile(await sessionFile())).entries);
}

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
